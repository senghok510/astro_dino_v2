"""Head construction, LoRA correctness and the freeze/unfreeze bookkeeping."""

from __future__ import annotations

import pytest
import torch

from astrodino import NUM_CLASSES
from astrodino.config import LoraConfig, ModelConfig, OptimConfig
from astrodino.models import (
    LoRAQKV,
    MorphologyMLP,
    build_model,
    build_optimizer,
    new_head_state,
    optimizer_param_groups,
)
from astrodino.utils import count_parameters


def test_head_matches_the_paper_architecture():
    head = MorphologyMLP(384, hidden_dim=256, num_classes=NUM_CLASSES)
    assert [type(m).__name__ for m in head.network] == ["Linear", "ReLU", "Linear"]
    assert head(torch.randn(4, 384)).shape == (4, NUM_CLASSES)
    # 384*256 + 256 + 256*10 + 10
    assert count_parameters(head)[1] == 101_130


def test_head_state_dict_keys_match_the_notebook_checkpoints():
    head = MorphologyMLP(384)
    assert set(head.state_dict()) == {
        "network.0.weight",
        "network.0.bias",
        "network.2.weight",
        "network.2.bias",
    }


def test_dropout_is_optional_and_off_by_default():
    assert len(MorphologyMLP(384).network) == 3
    assert len(MorphologyMLP(384, dropout=0.2).network) == 4


def test_new_head_state_is_seed_deterministic():
    cfg = ModelConfig()
    a = new_head_state(cfg, seed=42)
    b = new_head_state(cfg, seed=42)
    c = new_head_state(cfg, seed=43)
    assert torch.equal(a["network.0.weight"], b["network.0.weight"])
    assert not torch.equal(a["network.0.weight"], c["network.0.weight"])


def test_lora_starts_as_an_exact_no_op():
    """B is initialised to zero, so the wrapped layer must match the original."""
    torch.manual_seed(0)
    base = torch.nn.Linear(384, 3 * 384)
    adapter = LoRAQKV(base, rank=8, alpha=16)
    tokens = torch.randn(2, 5, 384)
    torch.testing.assert_close(adapter(tokens), base(tokens))


def test_lora_changes_only_its_target_slices_once_trained():
    torch.manual_seed(0)
    base = torch.nn.Linear(384, 3 * 384)
    adapter = LoRAQKV(base, rank=4, alpha=8, targets=("q", "v"))
    with torch.no_grad():  # simulate a training step moving B away from zero
        adapter.q_B.weight.normal_(0, 0.1)
        adapter.v_B.weight.normal_(0, 0.1)
    tokens = torch.randn(2, 5, 384)
    delta = (adapter(tokens) - base(tokens)).abs()
    q, k, v = delta.chunk(3, dim=-1)
    assert q.max() > 0 and v.max() > 0
    assert torch.equal(k, torch.zeros_like(k))  # K is never adapted


def test_lora_scaling_follows_alpha_over_rank():
    torch.manual_seed(0)
    base = torch.nn.Linear(64, 192)
    assert LoRAQKV(base, rank=8, alpha=16).scaling == pytest.approx(2.0)
    assert LoRAQKV(torch.nn.Linear(64, 192), rank=16, alpha=16).scaling == pytest.approx(1.0)


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"rank": 0}, "rank must be >= 1"),
        ({"targets": ()}, "at least one target"),
        ({"targets": ("q", "x")}, "subset of q/k/v"),
    ],
)
def test_lora_rejects_bad_arguments(kwargs, message):
    with pytest.raises(ValueError, match=message):
        LoRAQKV(torch.nn.Linear(64, 192), **kwargs)


def test_lora_rejects_a_non_fused_projection():
    with pytest.raises(ValueError, match="fused qkv"):
        LoRAQKV(torch.nn.Linear(64, 64))


def test_frozen_mode_is_just_the_head():
    model = build_model(ModelConfig(mode="frozen", hidden_dim=32))
    assert isinstance(model, MorphologyMLP)
    assert model(torch.randn(2, 384)).shape == (2, NUM_CLASSES)


def test_lastblock_unfreezes_exactly_the_final_block(stub_backbone):
    cfg = ModelConfig(mode="lastblock", hidden_dim=32)
    model = build_model(cfg)
    n_blocks = len(model.backbone.blocks)
    trainable = {n for n, p in model.backbone.named_parameters() if p.requires_grad}
    assert trainable
    assert all(n.startswith(f"blocks.{n_blocks - 1}.") for n in trainable)
    for block in list(model.backbone.blocks)[:-1]:
        assert all(not p.requires_grad for p in block.parameters())


def test_lora_mode_trains_only_the_adapters(stub_backbone):
    cfg = ModelConfig(mode="lora", hidden_dim=32)
    model = build_model(cfg, lora=LoraConfig(rank=8, targets=("q", "v")))
    trainable = {n for n, p in model.backbone.named_parameters() if p.requires_grad}
    last = len(model.backbone.blocks) - 1
    assert trainable == {
        f"blocks.{last}.attn.qkv.{t}_{s}.weight" for t in ("q", "v") for s in ("A", "B")
    }
    # 4 matrices x 384 x 8 = 12,288, matching the notebook's reported count.
    assert sum(p.numel() for p in model.trainable_backbone_parameters()) == 12_288


def test_lora_can_span_several_blocks(stub_backbone):
    model = build_model(ModelConfig(mode="lora", hidden_dim=32), lora=LoraConfig(last_n_blocks=2))
    adapted = {n.split(".")[1] for n, p in model.backbone.named_parameters() if p.requires_grad}
    assert len(adapted) == 2


def test_lora_is_far_cheaper_than_the_last_block(stub_backbone):
    lora = count_parameters(build_model(ModelConfig(mode="lora", hidden_dim=32), lora=LoraConfig()))
    lastblock = count_parameters(build_model(ModelConfig(mode="lastblock", hidden_dim=32)))
    assert lora[0] < lastblock[0]


def test_adapted_train_mode_keeps_frozen_parts_in_eval(stub_backbone):
    model = build_model(ModelConfig(mode="lastblock", hidden_dim=32))
    model.train()
    assert model.head.training
    assert model.backbone.blocks[-1].training
    assert not model.backbone.blocks[0].training
    assert not model.backbone.norm.training


def test_adapted_forward_produces_gradients_only_where_expected(stub_backbone):
    model = build_model(ModelConfig(mode="lora", hidden_dim=32), lora=LoraConfig())
    model.train()
    model(torch.randn(2, 3, 56, 56)).sum().backward()
    adapter = model.backbone.blocks[-1].attn.qkv
    assert adapter.q_A.weight.grad is not None
    assert adapter.base.weight.grad is None
    assert model.backbone.blocks[0].attn.qkv.weight.grad is None


def test_frozen_mode_cannot_be_built_as_an_adapted_model(stub_backbone):
    from astrodino.models import AdaptedDINOv2

    with pytest.raises(ValueError, match="cached embeddings"):
        AdaptedDINOv2(ModelConfig(mode="frozen"))


def test_optimizer_groups_separate_backbone_and_head_rates(stub_backbone):
    cfg = ModelConfig(mode="lastblock", hidden_dim=32)
    optim_cfg = OptimConfig(head_lr=1e-3, backbone_lr=1e-5)
    model = build_model(cfg)
    groups = optimizer_param_groups(model, cfg, optim_cfg, LoraConfig())
    assert [g["name"] for g in groups] == ["backbone", "head"]
    assert groups[0]["lr"] == pytest.approx(1e-5)
    assert groups[1]["lr"] == pytest.approx(1e-3)


def test_lora_group_uses_the_lora_learning_rate(stub_backbone):
    cfg = ModelConfig(mode="lora", hidden_dim=32)
    model = build_model(cfg, lora=LoraConfig(lr=5e-4))
    groups = optimizer_param_groups(model, cfg, OptimConfig(), LoraConfig(lr=5e-4))
    assert groups[0]["lr"] == pytest.approx(5e-4)


def test_frozen_optimizer_has_one_group():
    cfg = ModelConfig(mode="frozen", hidden_dim=32)
    optimizer = build_optimizer(build_model(cfg), cfg, OptimConfig(), LoraConfig())
    assert len(optimizer.param_groups) == 1
