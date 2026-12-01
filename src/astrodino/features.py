"""Embedding extraction with a content-addressed cache.

Extracting 17,736 embeddings is the slowest step in the pipeline and its result
depends only on (dataset revision, backbone, preprocessing). Caching it against
a fingerprint of exactly those inputs means the probe can be re-run, re-seeded
and re-tuned in seconds, and a stale cache can never be silently reused.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import DataConfig, ModelConfig
from .data import GalaxyBundle, GalaxyImageDataset, build_transform, make_loader
from .utils import get_logger

LOGGER = get_logger()


@dataclass
class FeatureSet:
    """Embeddings aligned row-for-row with the dataset's own indexing."""

    features: np.ndarray
    labels: np.ndarray
    fingerprint: str
    metadata: dict[str, Any]

    def __post_init__(self) -> None:
        if self.features.shape[0] != self.labels.shape[0]:
            raise ValueError(
                f"features ({self.features.shape[0]}) and labels "
                f"({self.labels.shape[0]}) disagree on row count"
            )
        if not np.isfinite(self.features).all():
            raise ValueError("extracted embeddings contain NaN or inf")

    def __len__(self) -> int:
        return self.features.shape[0]

    @property
    def dim(self) -> int:
        return self.features.shape[1]

    def subset(self, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        indices = np.asarray(indices, dtype=np.int64)
        return self.features[indices], self.labels[indices]

    def tensor_dataset(self, indices: np.ndarray):
        from torch.utils.data import TensorDataset

        x, y = self.subset(indices)
        return TensorDataset(torch.from_numpy(x), torch.from_numpy(y.astype(np.int64)))


def cache_metadata(
    bundle: GalaxyBundle, data_cfg: DataConfig, model_cfg: ModelConfig
) -> dict[str, Any]:
    """Every input that can change an embedding, and nothing that cannot."""
    return {
        "dataset_id": bundle.dataset_id,
        "dataset_revision": bundle.revision,
        "split": data_cfg.split,
        "n_images": len(bundle),
        "backbone": model_cfg.backbone,
        "embedding_dim": model_cfg.embedding_dim,
        # Both of these change the embeddings. embedding_dim does not imply
        # them: cls and patch_mean produce the same width from different
        # tokens, and cls_patch at one layer matches cls at two.
        "pooling": model_cfg.pooling,
        "n_last_layers": model_cfg.n_last_layers,
        "patch_size": model_cfg.patch_size,
        "image_size": data_cfg.image_size,
        "interpolation": "bicubic",
        "normalize_mean": list(data_cfg.normalize_mean),
        "normalize_std": list(data_cfg.normalize_std),
        # Augmentation is never applied during extraction, recorded for clarity.
        "augment": False,
    }


def fingerprint(metadata: dict[str, Any]) -> str:
    payload = json.dumps(metadata, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def cache_path(cache_dir: str | Path, metadata: dict[str, Any]) -> Path:
    digest = fingerprint(metadata)
    return Path(cache_dir) / f"{metadata['backbone']}_{digest}.npz"


@torch.inference_mode()
def extract_features(
    backbone: torch.nn.Module,
    loader,
    device,
    amp: bool = False,
    desc: str = "Extracting embeddings",
) -> tuple[np.ndarray, np.ndarray]:
    """Run the frozen backbone over a loader and return ``(features, labels)``."""
    from tqdm.auto import tqdm

    backbone.eval()
    device = torch.device(str(device))
    use_amp = bool(amp) and device.type == "cuda"

    feature_chunks: list[np.ndarray] = []
    label_chunks: list[np.ndarray] = []

    for images, batch_labels in tqdm(loader, desc=desc, unit="batch"):
        images = images.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            embeddings = backbone(images)
        feature_chunks.append(embeddings.float().cpu().numpy())
        label_chunks.append(batch_labels.numpy())

    return (
        np.concatenate(feature_chunks).astype(np.float32),
        np.concatenate(label_chunks).astype(np.int64),
    )


def load_or_extract(
    bundle: GalaxyBundle,
    data_cfg: DataConfig,
    model_cfg: ModelConfig,
    device,
    cache_dir: str | Path,
    batch_size: int = 32,
    num_workers: int = 0,
    amp: bool = False,
    seed: int = 42,
    force: bool = False,
) -> FeatureSet:
    """Return cached embeddings when the fingerprint matches, else extract them."""
    metadata = cache_metadata(bundle, data_cfg, model_cfg)
    digest = fingerprint(metadata)
    path = cache_path(cache_dir, metadata)

    if path.exists() and not force:
        with np.load(path, allow_pickle=False) as cached:
            cached_digest = str(cached["fingerprint"].item())
            if cached_digest == digest and np.array_equal(cached["labels"], bundle.labels):
                LOGGER.info("Reusing cached embeddings %s", path)
                return FeatureSet(
                    features=cached["features"].copy(),
                    labels=cached["labels"].copy(),
                    fingerprint=digest,
                    metadata=metadata,
                )
        LOGGER.warning("Cache at %s does not match this configuration; re-extracting", path)

    from .backbones import FeatureBackbone

    backbone = FeatureBackbone(model_cfg).to(device)
    backbone.eval()
    backbone.requires_grad_(False)

    dataset = GalaxyImageDataset(
        bundle,
        np.arange(len(bundle)),  # full dataset, in original row order
        build_transform(data_cfg, train=False),
    )
    loader = make_loader(
        dataset,
        batch_size=batch_size,
        shuffle=False,  # preserves alignment with the original row indices
        num_workers=num_workers,
        seed=seed,
        pin_memory=torch.device(str(device)).type == "cuda",
    )

    features, labels = extract_features(backbone, loader, device, amp=amp)

    if not np.array_equal(labels, bundle.labels):
        raise RuntimeError(
            "extracted labels drifted from the dataset order; "
            "the feature loader must not shuffle"
        )
    if features.shape[1] != model_cfg.embedding_dim:
        raise RuntimeError(
            f"{model_cfg.backbone} produced {features.shape[1]}-d embeddings, "
            f"expected {model_cfg.embedding_dim}"
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        features=features,
        labels=labels,
        fingerprint=digest,
        metadata=json.dumps(metadata, sort_keys=True),
    )
    LOGGER.info("Saved embeddings %s %s", features.shape, path)

    del backbone
    free_memory()

    return FeatureSet(features=features, labels=labels, fingerprint=digest, metadata=metadata)


def free_memory() -> None:
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
