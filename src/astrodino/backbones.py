"""Loading pretrained DINO / DINOv2 backbones from torch.hub."""

from __future__ import annotations

from .config import BACKBONE_EMBEDDING_DIMS
from .utils import get_logger

LOGGER = get_logger()

DINOV2_HUB_REPO = "facebookresearch/dinov2"
# Section 5.1 uses the *original* DINO (not v2) at patch size 8, because its
# finer 28x28 patch grid gives usable segmentation masks.
DINO_HUB_REPO = "facebookresearch/dino:main"


def load_dinov2(name: str = "dinov2_vits14", device=None, eval_mode: bool = True):
    """Load a pretrained DINOv2 ViT and report its embedding width."""
    import torch

    if name not in BACKBONE_EMBEDDING_DIMS:
        raise ValueError(
            f"unknown backbone {name!r}; choose from {sorted(BACKBONE_EMBEDDING_DIMS)}"
        )
    LOGGER.info("Loading %s from torch.hub (%s)", name, DINOV2_HUB_REPO)
    model = torch.hub.load(DINOV2_HUB_REPO, name, pretrained=True, trust_repo=True)
    expected = BACKBONE_EMBEDDING_DIMS[name]
    actual = getattr(model, "embed_dim", expected)
    if actual != expected:
        raise RuntimeError(
            f"{name} reports embed_dim={actual} but the config expects {expected}"
        )
    if device is not None:
        model = model.to(device)
    if eval_mode:
        model.eval()
    return model


def load_dino_vits8(device=None):
    """Load the original DINO ViT-S/8 used for attention-based segmentation."""
    import torch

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
