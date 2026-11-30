"""Loading pretrained DINO / DINOv2 / DINOv3 backbones.

Two families, loaded two different ways:

* **DINOv2** (what the paper evaluates) comes from ``torch.hub`` and returns the
  CLS token directly from ``forward``.
* **DINOv3** (Meta, Aug 2025 -- the current generation) is distributed through
  the Hugging Face Hub under a gated licence, and its ``forward`` returns a full
  token sequence rather than a pooled vector.

:class:`FeatureBackbone` wraps either one so the rest of the pipeline sees a
single interface: images in, one feature vector per image out.
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn

from .config import BACKBONES, BackboneSpec, ModelConfig
from .utils import get_logger

LOGGER = get_logger()

DINOV2_HUB_REPO = "facebookresearch/dinov2"
# Section 5.1 uses the *original* DINO (not v2) at patch size 8, because its
# finer 28x28 patch grid gives usable segmentation masks.
DINO_HUB_REPO = "facebookresearch/dino:main"

GATED_HELP = (
    "DINOv3 weights are licence-gated. Accept the licence on the model page, "
    "then authenticate with `huggingface-cli login` or set HF_TOKEN. "
    "See https://github.com/facebookresearch/dinov3"
)


def resolve_spec(name: str) -> BackboneSpec:
    if name not in BACKBONES:
        raise ValueError(f"unknown backbone {name!r}; choose from {sorted(BACKBONES)}")
    return BACKBONES[name]


def load_dinov2(name: str = "dinov2_vits14", device=None, eval_mode: bool = True):
    """Load a pretrained DINOv2 ViT from torch.hub."""
    spec = resolve_spec(name)
    if spec.family != "dinov2":
        raise ValueError(f"{name} is not a DINOv2 backbone; use load_backbone()")

    LOGGER.info("Loading %s from torch.hub (%s)", name, DINOV2_HUB_REPO)
    model = torch.hub.load(DINOV2_HUB_REPO, spec.source, pretrained=True, trust_repo=True)
    actual = getattr(model, "embed_dim", spec.embed_dim)
    if actual != spec.embed_dim:
        raise RuntimeError(
            f"{name} reports embed_dim={actual} but the registry expects {spec.embed_dim}"
        )
    if device is not None:
        model = model.to(device)
    if eval_mode:
        model.eval()
    return model


def load_dinov3(name: str, device=None, eval_mode: bool = True):
    """Load a pretrained DINOv3 ViT from the Hugging Face Hub.

    Needs ``transformers>=4.56`` and an accepted licence; the weights are gated.
    """
    spec = resolve_spec(name)
    if spec.family != "dinov3":
        raise ValueError(f"{name} is not a DINOv3 backbone; use load_backbone()")

    try:
        from transformers import AutoModel
    except ImportError as error:  # pragma: no cover - optional dependency
        raise ImportError(
            "DINOv3 needs the transformers package: pip install 'transformers>=4.56'"
        ) from error

    LOGGER.info("Loading %s from the Hugging Face Hub (%s)", name, spec.source)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    try:
        model = AutoModel.from_pretrained(spec.source, token=token)
    except Exception as error:  # noqa: BLE001 - re-raised with actionable advice
        raise RuntimeError(f"could not load {spec.source}. {GATED_HELP}") from error

    actual = getattr(getattr(model, "config", None), "hidden_size", spec.embed_dim)
    if actual != spec.embed_dim:
        raise RuntimeError(
            f"{name} reports hidden_size={actual} but the registry expects "
            f"{spec.embed_dim}; update BACKBONES in config.py"
        )
    if device is not None:
        model = model.to(device)
    if eval_mode:
        model.eval()
    return model


def load_raw_backbone(name: str, device=None, eval_mode: bool = True):
    """Load either family by name, without the pooling wrapper."""
    spec = resolve_spec(name)
    if spec.family == "dinov2":
        return load_dinov2(name, device=device, eval_mode=eval_mode)
    if spec.family == "dinov3":
        return load_dinov3(name, device=device, eval_mode=eval_mode)
    raise ValueError(f"unhandled backbone family {spec.family!r}")  # pragma: no cover


class FeatureBackbone(nn.Module):
    """Uniform ``images -> [batch, embedding_dim]`` view over either family.

    Handles three things the raw models do differently:

    1. **Pooling.** DINOv2's ``forward`` already returns CLS. To pool any other
       way, or to reach intermediate layers, the token sequence is needed, so
       this uses each family's own "give me the tokens" entry point.
    2. **Multi-layer features.** With ``n_last_layers > 1`` the pooled output of
       each of the last N blocks is concatenated -- the paper's "+ms" idea from
       section 6, applied to classification rather than segmentation.
    3. **Naming.** DINOv2 calls its blocks ``.blocks``; HF DINOv3 calls them
       ``.layer`` inside ``.encoder``. :func:`transformer_blocks` papers over it
       so the LoRA and last-block adaptation modes work on both.
    """

    def __init__(self, cfg: ModelConfig, model: nn.Module | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.spec = resolve_spec(cfg.backbone)
        self.backbone = model if model is not None else load_raw_backbone(cfg.backbone)
        self.pooling = cfg.pooling
        self.n_last_layers = cfg.n_last_layers

    @property
    def blocks(self) -> nn.ModuleList:
        return transformer_blocks(self.backbone)

    def _token_sequences(self, images: torch.Tensor) -> list[torch.Tensor]:
        """Return the last N layers' token sequences, oldest layer first."""
        n = self.n_last_layers
        if self.spec.family == "dinov2":
            # get_intermediate_layers(..., reshape=False) yields patch tokens
            # only, so ask for the class token separately and re-join them.
            outputs = self.backbone.get_intermediate_layers(
                images, n=n, return_class_token=True, norm=True
            )
            return [
                torch.cat([cls.unsqueeze(1), patches], dim=1) for patches, cls in outputs
            ]
        result = self.backbone(images, output_hidden_states=True)
        # hidden_states[0] is the embedding output; the last N are the deepest.
        return list(result.hidden_states[-n:])

    def _pool(self, tokens: torch.Tensor) -> torch.Tensor:
        """Reduce ``[batch, tokens, dim]`` to ``[batch, width]``."""
        n_register = getattr(getattr(self.backbone, "config", None), "num_register_tokens", 0) or 0
        cls_token = tokens[:, 0]
        # Skip CLS and any register tokens before averaging the patch tokens.
        patch_tokens = tokens[:, 1 + n_register :].mean(dim=1)
        if self.pooling == "cls":
            return cls_token
        if self.pooling == "patch_mean":
            return patch_tokens
        return torch.cat([cls_token, patch_tokens], dim=1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if self.spec.family == "dinov2" and self.pooling == "cls" and self.n_last_layers == 1:
            # Fast path: this is exactly what the paper and the notebooks did.
            return self.backbone(images)
        return torch.cat([self._pool(tokens) for tokens in self._token_sequences(images)], dim=1)


def transformer_blocks(model: nn.Module) -> nn.ModuleList:
    """The list of transformer blocks, whatever the implementation calls it."""
    if hasattr(model, "blocks"):
        return model.blocks
    encoder = getattr(model, "encoder", None)
    if encoder is not None and hasattr(encoder, "layer"):
        return encoder.layer
    if encoder is not None and hasattr(encoder, "layers"):
        return encoder.layers
    raise AttributeError(
        f"cannot find the transformer blocks on {type(model).__name__}; "
        "extend transformer_blocks() for this architecture"
    )


def attention_qkv(block: nn.Module) -> tuple[nn.Module, str]:
    """Return ``(parent_module, attribute_name)`` of a block's fused qkv linear.

    DINOv2 fuses q, k and v into one ``attn.qkv`` linear. Hugging Face ViTs
    usually keep them separate, so a fused projection is not guaranteed; the
    caller gets a clear error rather than a silent no-op adapter.
    """
    attn = getattr(block, "attn", None) or getattr(block, "attention", None)
    if attn is None:
        raise AttributeError(f"block {type(block).__name__} has no attention module")
    for holder in (attn, getattr(attn, "attention", None)):
        if holder is not None and hasattr(holder, "qkv"):
            return holder, "qkv"
    raise AttributeError(
        f"{type(attn).__name__} has no fused qkv projection; "
        "LoRA here would need separate q/k/v adapters"
    )


def load_dino_vits8(device=None):
    """Load the original DINO ViT-S/8 used for attention-based segmentation."""
    LOGGER.info("Loading dino_vits8 from torch.hub (%s)", DINO_HUB_REPO)
    model = torch.hub.load(DINO_HUB_REPO, "dino_vits8", pretrained=True, trust_repo=True)
    if not hasattr(model, "get_last_selfattention"):
        raise RuntimeError(
            "the loaded DINO model has no get_last_selfattention(); "
            "attention extraction needs the facebookresearch/dino ViT"
        )
    if device is not None:
        model = model.to(device)
    model.eval()
    model.requires_grad_(False)
    return model


def freeze(module) -> None:
    module.eval()
    module.requires_grad_(False)
