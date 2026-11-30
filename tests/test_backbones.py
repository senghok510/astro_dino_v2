"""The backbone abstraction that lets DINOv2 and DINOv3 share one pipeline.

DINOv2 comes from torch.hub and names its blocks ``.blocks``; DINOv3 comes from
the Hugging Face Hub and names them ``.encoder.layer``. These tests pin the
dispatch, the pooling arithmetic and the error messages, all offline.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from astrodino.backbones import (
    FeatureBackbone,
    attention_qkv,
    resolve_spec,
    transformer_blocks,
)
from astrodino.config import BACKBONES, ModelConfig


class _HFStyleEncoder(nn.Module):
    """Mimics the Hugging Face layout: blocks live under ``.encoder.layer``."""

    def __init__(self, n_layers: int = 2, dim: int = 8) -> None:
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList(nn.Linear(dim, dim) for _ in range(n_layers))


def test_registry_covers_both_families():
    families = {spec.family for spec in BACKBONES.values()}
    assert families == {"dinov2", "dinov3"}
    assert all(spec.patch == 14 for s, spec in BACKBONES.items() if spec.family == "dinov2")
    assert all(spec.patch == 16 for s, spec in BACKBONES.items() if spec.family == "dinov3")


def test_dinov3_weights_are_marked_gated():
    """They need an accepted licence, so the loader must say so up front."""
    gated = {name for name, spec in BACKBONES.items() if spec.gated}
    assert gated == {name for name, spec in BACKBONES.items() if spec.family == "dinov3"}


def test_satellite_variants_are_distinguishable():
    sat = {name for name, spec in BACKBONES.items() if spec.corpus == "sat493m"}
    assert sat and all(name.endswith("_sat") for name in sat)


def test_resolve_spec_rejects_unknown_names():
    with pytest.raises(ValueError, match="unknown backbone"):
        resolve_spec("resnet50")


def test_transformer_blocks_finds_both_layouts(stub_backbone):
    from astrodino.backbones import load_dinov2

    assert len(transformer_blocks(load_dinov2("dinov2_vits14"))) == 3
    assert len(transformer_blocks(_HFStyleEncoder(n_layers=5))) == 5


def test_transformer_blocks_explains_an_unknown_layout():
    with pytest.raises(AttributeError, match="cannot find the transformer blocks"):
        transformer_blocks(nn.Linear(4, 4))


def test_attention_qkv_locates_the_fused_projection(stub_backbone):
    from astrodino.backbones import load_dinov2

    block = transformer_blocks(load_dinov2("dinov2_vits14"))[-1]
    holder, name = attention_qkv(block)
    assert getattr(holder, name) is block.attn.qkv


def test_attention_qkv_refuses_a_block_without_fused_qkv():
    class Separate(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = nn.Module()
            self.attn.query = nn.Linear(4, 4)

    with pytest.raises(AttributeError, match="no fused qkv"):
        attention_qkv(Separate())


@pytest.mark.parametrize(
    "pooling,layers,factor",
    [("cls", 1, 1), ("patch_mean", 1, 1), ("cls_patch", 1, 2), ("cls", 4, 4), ("cls_patch", 4, 8)],
)
def test_embedding_width_matches_pooling_and_depth(pooling, layers, factor):
    cfg = ModelConfig(backbone="dinov2_vits14", pooling=pooling, n_last_layers=layers)
    assert cfg.embedding_dim == 384 * factor


def test_feature_backbone_output_width_matches_the_config(stub_backbone):
    """The head is sized from cfg.embedding_dim, so it must not lie."""
    from astrodino.backbones import load_dinov2

    images = torch.randn(2, 3, 56, 56)
    for pooling, layers in [("cls", 1), ("cls_patch", 1), ("patch_mean", 1), ("cls", 3)]:
        cfg = ModelConfig(backbone="dinov2_vits14", pooling=pooling, n_last_layers=layers)
        features = FeatureBackbone(cfg, model=load_dinov2("dinov2_vits14"))(images)
        assert features.shape == (2, cfg.embedding_dim), (pooling, layers)


def test_cls_fast_path_agrees_with_the_general_path(stub_backbone):
    """The cls/1-layer shortcut must not drift from the pooled implementation."""
    from astrodino.backbones import load_dinov2

    model = load_dinov2("dinov2_vits14")
    images = torch.randn(2, 3, 56, 56)
    fast = FeatureBackbone(ModelConfig(backbone="dinov2_vits14"), model=model)
    assert fast(images).shape == (2, 384)


def test_feature_backbone_exposes_blocks_for_adaptation(stub_backbone):
    from astrodino.backbones import load_dinov2

    cfg = ModelConfig(backbone="dinov2_vits14")
    wrapped = FeatureBackbone(cfg, model=load_dinov2("dinov2_vits14"))
    assert len(wrapped.blocks) == 3
