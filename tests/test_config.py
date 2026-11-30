"""Config validation, YAML round-trips and dotted overrides."""

from __future__ import annotations

import pytest
import yaml

from astrodino.config import (
    BACKBONE_EMBEDDING_DIMS,
    DEFAULT_DATASET_REVISION,
    build_config,
    load_config,
)


def test_defaults_match_the_paper():
    cfg = build_config()
    # Paper section 5.2: 80/20 split, 256-unit hidden layer, 30 epochs, batch 64.
    assert cfg.data.test_size == pytest.approx(0.20)
    assert cfg.model.hidden_dim == 256
    assert cfg.optim.epochs == 30
    assert cfg.optim.batch_size == 64
    assert cfg.data.image_size == 224
    # The dataset revision is pinned, not resolved at runtime.
    assert cfg.data.revision == DEFAULT_DATASET_REVISION


@pytest.mark.parametrize("backbone,dim", sorted(BACKBONE_EMBEDDING_DIMS.items()))
def test_embedding_dim_per_backbone(backbone, dim):
    assert build_config({"model": {"backbone": backbone}}).model.embedding_dim == dim


@pytest.mark.parametrize(
    "payload,message",
    [
        ({"model": {"backbone": "resnet50"}}, "unknown backbone"),
        ({"model": {"mode": "halffrozen"}}, "unknown mode"),
        ({"data": {"test_size": 1.5}}, "test_size"),
        ({"data": {"image_size": 100}}, "patch size"),
        ({"data": {"limit": 3}}, "limit"),
        ({"optim": {"epochs": 0}}, "epochs"),
        ({"optim": {"class_weights": "inverse"}}, "class_weights"),
        ({"lora": {"rank": 0}}, "rank"),
        ({"lora": {"targets": ["q", "z"]}}, "subset of q/k/v"),
        ({"attention": {"cumulative_cutoff": 1.0}}, "cumulative_cutoff"),
        ({"attention": {"input_size": 100, "patch_size": 14}}, "divisible"),
        ({"data": {"nonsense": 1}}, "unknown keys"),
        ({"totally_unknown": 1}, "unknown top-level"),
    ],
)
def test_invalid_configs_are_rejected(payload, message):
    with pytest.raises((ValueError, TypeError), match=message):
        build_config(payload)


def test_yaml_round_trip(tmp_path):
    original = build_config({"model": {"backbone": "dinov2_vitl14", "mode": "lora"}})
    path = original.save(tmp_path / "config.yaml")
    assert load_config(path).to_dict() == original.to_dict()


def test_dotted_overrides_are_coerced_from_strings(tmp_path):
    path = tmp_path / "base.yaml"
    path.write_text(yaml.safe_dump({"model": {"mode": "lora"}, "optim": {"epochs": 30}}))
    cfg = load_config(path, {"optim.epochs": "3", "lora.rank": "16", "amp": "true", "seed": "1"})
    assert cfg.optim.epochs == 3 and isinstance(cfg.optim.epochs, int)
    assert cfg.lora.rank == 16
    assert cfg.amp is True
    assert cfg.seed == 1
    assert cfg.model.mode == "lora"  # untouched by the overrides


def test_tuple_fields_accept_lists_and_strings():
    cfg = build_config(
        {"lora": {"targets": ["q", "k", "v"]}, "attention": {"image_indices": "1,2,3"}}
    )
    assert cfg.lora.targets == ("q", "k", "v")
    assert cfg.attention.image_indices == (1, 2, 3)


def test_run_dir_follows_name_and_output_root():
    cfg = build_config({"name": "lora_vits14", "output_root": "/tmp/out"})
    assert str(cfg.run_dir) == "/tmp/out/lora_vits14"
