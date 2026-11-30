"""Section 5.1: unsupervised segmentation from DINO ViT-S/8 attention.

The paper reshapes the last block's CLS attention into a 28x28 patch grid per
head (224/8 = 28, so 784 weights), upsamples it to image resolution with
nearest-neighbour interpolation, and keeps the patches that account for the top
40% of attention mass -- stated in the paper as "a 0.6 threshold".

That phrasing is worth spelling out, because it reads like a threshold on
individual attention values and is not one: it is a cutoff on the *cumulative*
distribution of sorted attention. Thresholding raw values at 0.6 would keep
nothing at all, since each of 784 patches holds ~0.001 of the mass.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .config import AttentionConfig, DataConfig
from .utils import get_logger

LOGGER = get_logger()


@dataclass
class AttentionResult:
    """Per-head attention maps and binary masks for one image."""

    image: np.ndarray
    attention_maps: np.ndarray
    masks: np.ndarray
    patch_attention: np.ndarray
    retained_mass: np.ndarray
    grid_shape: tuple[int, int]
    index: int | None = None

    @property
    def n_heads(self) -> int:
        return self.attention_maps.shape[0]

    def mask_fractions(self) -> np.ndarray:
        """Fraction of the image area each head's mask covers."""
        return self.masks.reshape(self.n_heads, -1).mean(axis=1)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            image=self.image,
            attention_maps=self.attention_maps,
            masks=self.masks,
            patch_attention=self.patch_attention,
            retained_mass=self.retained_mass,
            grid_shape=np.asarray(self.grid_shape),
        )
        return path

    def summary(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "n_heads": int(self.n_heads),
            "grid_shape": list(self.grid_shape),
            "retained_attention_mass": [round(float(v), 4) for v in self.retained_mass],
            "mask_area_fraction": [round(float(v), 4) for v in self.mask_fractions()],
        }


def build_attention_transform(cfg: AttentionConfig, data_cfg: DataConfig):
    """Same preprocessing as classification, at the ViT-S/8 input size."""
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize(
                (cfg.input_size, cfg.input_size),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=list(data_cfg.normalize_mean), std=list(data_cfg.normalize_std)
            ),
        ]
    )


def cumulative_mass_mask(
    patch_attention: torch.Tensor, cumulative_cutoff: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the highest-attention patches above a cumulative-mass cutoff.

    Args:
        patch_attention: ``[heads, patches]`` CLS-to-patch attention, unnormalised.
        cumulative_cutoff: discard patches making up this much of the sorted
            mass from the bottom; 0.60 keeps roughly the top 40%.

    Returns:
        ``(masks, retained_mass)`` where masks is a ``[heads, patches]`` bool
        tensor and retained_mass is the mass actually kept per head. The latter
        lands slightly above ``1 - cutoff`` because patches are discrete.
    """
    if not 0.0 < cumulative_cutoff < 1.0:
        raise ValueError(f"cumulative_cutoff must be in (0, 1), got {cumulative_cutoff}")
    if patch_attention.ndim != 2:
        raise ValueError(f"expected [heads, patches], got shape {tuple(patch_attention.shape)}")

    sorted_attention, sorted_indices = torch.sort(patch_attention, dim=1)
    # Normalise over image patches only; CLS self-attention is excluded upstream.
    sorted_attention = sorted_attention / sorted_attention.sum(dim=1, keepdim=True).clamp_min(1e-12)
    cumulative = torch.cumsum(sorted_attention, dim=1)
    keep_sorted = cumulative > cumulative_cutoff

    masks = torch.zeros_like(patch_attention, dtype=torch.bool)
    masks.scatter_(dim=1, index=sorted_indices, src=keep_sorted)

    normalized = patch_attention / patch_attention.sum(dim=1, keepdim=True).clamp_min(1e-12)
    retained_mass = (normalized * masks).sum(dim=1)
    return masks, retained_mass


@torch.inference_mode()
def extract_attention(
    model: torch.nn.Module,
    image,
    cfg: AttentionConfig,
    data_cfg: DataConfig,
    device,
    index: int | None = None,
) -> AttentionResult:
    """Attention maps and segmentation masks for one PIL image."""
    from PIL import Image

    device = torch.device(str(device))
    image = image.convert("RGB")
    display_image = image.resize(
        (cfg.input_size, cfg.input_size), resample=Image.Resampling.BICUBIC
    )

    transform = build_attention_transform(cfg, data_cfg)
    x = transform(image).unsqueeze(0).to(device)

    # [batch, heads, tokens, tokens]
    attention = model.get_last_selfattention(x)
    # Token 0 is CLS; tokens 1.. are image patches. -> [heads, patches]
    cls_attention = attention[0, :, 0, 1:]

    n_heads, n_patches = cls_attention.shape
    grid_height = x.shape[-2] // cfg.patch_size
    grid_width = x.shape[-1] // cfg.patch_size
    if n_patches != grid_height * grid_width:
        raise RuntimeError(
            f"{n_patches} patch tokens do not fill a {grid_height}x{grid_width} grid; "
            f"check that patch_size={cfg.patch_size} matches the model"
        )

    masks, retained_mass = cumulative_mass_mask(cls_attention, cfg.cumulative_cutoff)

    patch_maps = cls_attention.reshape(n_heads, grid_height, grid_width)
    patch_masks = masks.reshape(n_heads, grid_height, grid_width)

    full_maps = F.interpolate(
        patch_maps.unsqueeze(0).float(), size=(cfg.input_size, cfg.input_size), mode="nearest"
    )[0]
    full_masks = F.interpolate(
        patch_masks.unsqueeze(0).float(), size=(cfg.input_size, cfg.input_size), mode="nearest"
    )[0].bool()

    return AttentionResult(
        image=np.asarray(display_image),
        attention_maps=full_maps.cpu().numpy(),
        masks=full_masks.cpu().numpy(),
        patch_attention=cls_attention.cpu().numpy(),
        retained_mass=retained_mass.cpu().numpy(),
        grid_shape=(grid_height, grid_width),
        index=index,
    )


def consensus_mask(result: AttentionResult, min_heads: int = 2) -> np.ndarray:
    """Pixels selected by at least ``min_heads`` attention heads.

    Not in the paper. Individual heads latch onto different structures -- one
    finds the central bulge, another the disc, another a background source --
    so intersecting them gives a single mask that is less head-dependent and a
    more honest starting point for the segmentation goal of section 6.
    """
    if min_heads < 1 or min_heads > result.n_heads:
        raise ValueError(f"min_heads must be in [1, {result.n_heads}], got {min_heads}")
    return result.masks.sum(axis=0) >= min_heads
