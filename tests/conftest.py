"""Shared fixtures.

The real DINOv2 weights come from torch.hub, so every test that needs a
backbone installs a tiny deterministic stub instead. That keeps the suite
offline, fast and CPU-only while still exercising the production code paths.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from astrodino.config import build_config  # noqa: E402

EMBED_DIM = 384
N_BLOCKS = 3


class _StubAttention(nn.Module):
    """Minimal attention block exposing the fused ``qkv`` that LoRA wraps."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, _k, v = self.qkv(x).chunk(3, dim=-1)
        return self.proj(q.tanh() * v)


class _StubBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _StubAttention(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.attn(self.norm1(x))


class StubDINOv2(nn.Module):
    """Patch-embed + a few blocks + CLS pooling, shaped like the real ViT."""

    def __init__(
        self, embed_dim: int = EMBED_DIM, patch: int = 14, n_blocks: int = N_BLOCKS
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.patch = patch
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch, stride=patch)
        self.blocks = nn.ModuleList(_StubBlock(embed_dim) for _ in range(n_blocks))
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed(images).flatten(2).transpose(1, 2)
        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens).mean(dim=1)

    def get_intermediate_layers(
        self, images: torch.Tensor, n: int = 1, return_class_token: bool = False, norm: bool = True
    ):
        """Mirror the real DINOv2 API: the last n layers' patch tokens (+ CLS)."""
        tokens = self.patch_embed(images).flatten(2).transpose(1, 2)
        outputs = []
        for block in self.blocks:
            tokens = block(tokens)
            outputs.append(self.norm(tokens) if norm else tokens)
        selected = outputs[-n:]
        if not return_class_token:
            return tuple(selected)
        # The real model keeps CLS separate from the patch tokens.
        return tuple((t, t.mean(dim=1)) for t in selected)

    def get_last_selfattention(self, images: torch.Tensor) -> torch.Tensor:
        """Deterministic stand-in shaped ``[batch, heads, tokens, tokens]``."""
        tokens = self.patch_embed(images).flatten(2).transpose(1, 2)
        n_tokens = tokens.shape[1] + 1  # plus CLS
        generator = torch.Generator().manual_seed(0)
        attention = torch.rand(1, 6, n_tokens, n_tokens, generator=generator)
        return attention / attention.sum(dim=-1, keepdim=True)


@pytest.fixture
def stub_backbone(monkeypatch):
    """Replace ``load_dinov2`` everywhere it is imported."""

    def _load(name="dinov2_vits14", device=None, eval_mode=True):
        torch.manual_seed(0)
        model = StubDINOv2()
        if device is not None:
            model = model.to(device)
        if eval_mode:
            model.eval()
        return model

    monkeypatch.setattr("astrodino.backbones.load_dinov2", _load)
    monkeypatch.setattr("astrodino.models.load_dinov2", _load)
    return _load


@pytest.fixture
def stub_dino_vits8(monkeypatch):
    """Replace the ViT-S/8 attention model with a 28x28-grid stub."""

    def _load(device=None):
        torch.manual_seed(0)
        model = StubDINOv2(patch=8)
        if device is not None:
            model = model.to(device)
        model.eval()
        return model

    monkeypatch.setattr("astrodino.backbones.load_dino_vits8", _load)
    monkeypatch.setattr("astrodino.pipeline.load_dino_vits8", _load, raising=False)
    return _load


@pytest.fixture
def smoke_config(tmp_path):
    """A tiny synthetic-data config that runs in seconds on CPU."""
    return build_config(
        {
            "name": "smoke",
            "seed": 7,
            "device": "cpu",
            "num_workers": 0,
            "output_root": str(tmp_path / "runs"),
            "feature_cache_dir": str(tmp_path / "cache"),
            "data": {
                "dataset_id": "synthetic",
                "revision": None,
                "limit": 120,
                "image_size": 56,
            },
            "model": {"backbone": "dinov2_vits14", "mode": "frozen", "hidden_dim": 32},
            "optim": {"epochs": 2, "batch_size": 16},
            "attention": {"input_size": 56, "patch_size": 8, "image_indices": (0, 1)},
        }
    )
