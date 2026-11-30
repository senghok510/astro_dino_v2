"""GZ10 dataset access, preprocessing and the train/val/test splits.

Paper section 5.2 preprocesses every image by resizing to 224x224, converting
to a tensor and normalising with ImageNet statistics, then splits 80/20
train/test. This module keeps that recipe, adds a validation split carved out
of the training portion (so no checkpoint is ever selected on test data), and
offers a ``synthetic`` dataset so the whole pipeline can be exercised offline.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import CLASS_NAMES, NUM_CLASSES
from .config import DataConfig
from .utils import get_logger, seed_worker

LOGGER = get_logger()

SYNTHETIC_DATASET_ID = "synthetic"


@dataclass
class Splits:
    """Disjoint index arrays into the underlying dataset."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray

    def __post_init__(self) -> None:
        pairs = (("train", "val"), ("train", "test"), ("val", "test"))
        for left, right in pairs:
            overlap = np.intersect1d(getattr(self, left), getattr(self, right))
            if overlap.size:
                raise ValueError(
                    f"{left}/{right} splits overlap on {overlap.size} indices "
                    f"(first few: {overlap[:5].tolist()})"
                )

    @property
    def sizes(self) -> dict[str, int]:
        return {"train": len(self.train), "val": len(self.val), "test": len(self.test)}

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, train=self.train, val=self.val, test=self.test)
        return path

    @classmethod
    def load(cls, path: str | Path) -> Splits:
        with np.load(path) as handle:
            return cls(train=handle["train"], val=handle["val"], test=handle["test"])


@dataclass
class GalaxyBundle:
    """A loaded dataset plus its label vector and resolved provenance."""

    dataset: Any
    labels: np.ndarray
    dataset_id: str
    revision: str | None
    image_column: str
    label_column: str

    def __len__(self) -> int:
        return len(self.labels)

    def image(self, index: int):
        """Return one RGB ``PIL.Image`` for display or attention extraction."""
        return self.dataset[int(index)][self.image_column].convert("RGB")

    def class_counts(self) -> np.ndarray:
        return np.bincount(self.labels, minlength=NUM_CLASSES)

    def provenance(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "revision": self.revision,
            "n_images": len(self),
            "class_counts": self.class_counts().tolist(),
        }


class _SyntheticGZ10:
    """Deterministic stand-in for GZ10 used by tests and ``--limit`` smoke runs.

    Each class gets a distinct colour bias and blob geometry, so a probe trained
    on real features is replaced by a task that is learnable but trivial. This
    exists only so the code paths can run with no network and no GPU.
    """

    def __init__(self, n_images: int = 240, size: int = 64, seed: int = 0) -> None:
        self.size = size
        rng = np.random.default_rng(seed)
        self.labels = np.sort(rng.integers(0, NUM_CLASSES, size=n_images)).astype(np.int64)
        # Guarantee every class appears at least twice so stratification works.
        self.labels[:NUM_CLASSES * 2] = np.repeat(np.arange(NUM_CLASSES), 2)
        self.labels = np.sort(self.labels)
        self._seeds = rng.integers(0, 2**31 - 1, size=n_images)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, Any]:
        from PIL import Image

        index = int(index)
        label = int(self.labels[index])
        rng = np.random.default_rng(int(self._seeds[index]))
        grid = np.linspace(-1.0, 1.0, self.size)
        xx, yy = np.meshgrid(grid, grid)
        # Elongation and rotation vary with the class label.
        angle = label * np.pi / NUM_CLASSES
        xr = xx * np.cos(angle) - yy * np.sin(angle)
        yr = xx * np.sin(angle) + yy * np.cos(angle)
        axis_ratio = 0.3 + 0.07 * label
        blob = np.exp(-(xr**2 + (yr / axis_ratio) ** 2) * 6.0)
        channels = []
        for channel in range(3):
            tint = 0.4 + 0.2 * np.cos(label + channel)
            noise = rng.normal(0.0, 0.03, size=blob.shape)
            channels.append(np.clip(blob * tint + 0.05 + noise, 0.0, 1.0))
        array = (np.stack(channels, axis=-1) * 255).astype(np.uint8)
        return {"rgb_image": Image.fromarray(array), "gz10_label": label}

    @property
    def column_names(self) -> list[str]:
        return ["rgb_image", "gz10_label"]


def load_galaxies(cfg: DataConfig) -> GalaxyBundle:
    """Load GZ10 from the Hugging Face Hub (or the synthetic stand-in)."""
    if cfg.dataset_id == SYNTHETIC_DATASET_ID:
        n_images = cfg.limit or 240
        LOGGER.info("Using the synthetic stand-in dataset (%d images)", n_images)
        dataset = _SyntheticGZ10(n_images=n_images)
        return GalaxyBundle(
            dataset=dataset,
            labels=np.asarray(dataset.labels, dtype=np.int64),
            dataset_id=SYNTHETIC_DATASET_ID,
            revision=None,
            image_column="rgb_image",
            label_column="gz10_label",
        )

    from datasets import load_dataset

    revision = cfg.revision
    if revision is None:
        from huggingface_hub import HfApi

        revision = HfApi().dataset_info(cfg.dataset_id).sha
        LOGGER.warning(
            "data.revision was null, so the run pinned the current Hub SHA %s. "
            "Record it in your config to keep the data fixed.",
            revision,
        )

    LOGGER.info("Loading %s @ %s (split=%s)", cfg.dataset_id, revision, cfg.split)
    dataset = load_dataset(cfg.dataset_id, revision=revision, split=cfg.split)

    for column in (cfg.image_column, cfg.label_column):
        if column not in dataset.column_names:
            raise KeyError(
                f"column {column!r} missing from {cfg.dataset_id}; "
                f"available: {dataset.column_names}"
            )

    labels = np.asarray(dataset[cfg.label_column], dtype=np.int64)
    present = np.unique(labels)
    if not np.array_equal(present, np.arange(NUM_CLASSES)):
        raise ValueError(
            f"expected labels 0..{NUM_CLASSES - 1}, found {present.tolist()}"
        )

    return GalaxyBundle(
        dataset=dataset,
        labels=labels,
        dataset_id=cfg.dataset_id,
        revision=revision,
        image_column=cfg.image_column,
        label_column=cfg.label_column,
    )


def subsample(labels: np.ndarray, limit: int, seed: int) -> np.ndarray:
    """Stratified subsample of ``limit`` indices, for fast smoke runs."""
    from sklearn.model_selection import train_test_split

    if limit >= len(labels):
        return np.arange(len(labels))
    keep, _ = train_test_split(
        np.arange(len(labels)),
        train_size=limit,
        random_state=seed,
        stratify=labels,
    )
    return np.sort(keep)


def make_splits(
    labels: np.ndarray,
    test_size: float,
    val_size: float,
    seed: int,
    indices: np.ndarray | None = None,
) -> Splits:
    """Stratified 80/20 train/test, then a stratified validation slice.

    Drawing test first and from a fixed seed means the test set is identical
    whichever adaptation mode runs, so the comparison table is apples to apples.
    """
    from sklearn.model_selection import train_test_split

    pool = np.arange(len(labels)) if indices is None else np.asarray(indices)
    train_pool, test_idx = train_test_split(
        pool,
        test_size=test_size,
        random_state=seed,
        stratify=labels[pool],
    )
    if val_size > 0.0:
        train_idx, val_idx = train_test_split(
            train_pool,
            test_size=val_size,
            random_state=seed,
            stratify=labels[train_pool],
        )
    else:
        train_idx, val_idx = train_pool, np.array([], dtype=train_pool.dtype)
    return Splits(train=np.sort(train_idx), val=np.sort(val_idx), test=np.sort(test_idx))


def split_summary(labels: np.ndarray, splits: Splits) -> str:
    """Per-class counts for each split, as a printable table."""
    from .utils import format_table

    rows = []
    for class_id, name in enumerate(CLASS_NAMES):
        rows.append(
            {
                "id": class_id,
                "class": name,
                "train": int(np.sum(labels[splits.train] == class_id)),
                "val": int(np.sum(labels[splits.val] == class_id)),
                "test": int(np.sum(labels[splits.test] == class_id)),
            }
        )
    rows.append(
        {
            "id": "",
            "class": "TOTAL",
            "train": len(splits.train),
            "val": len(splits.val),
            "test": len(splits.test),
        }
    )
    return format_table(rows, ["id", "class", "train", "val", "test"])


def build_transform(cfg: DataConfig, train: bool = False):
    """Paper preprocessing: bicubic resize, to-tensor, ImageNet normalisation.

    With ``data.augment`` and ``train=True``, adds the flips and 90-degree
    rotations that galaxy morphology is invariant to. Off by default because
    the paper does not use augmentation.
    """
    from torchvision import transforms

    steps = [
        transforms.Resize(
            (cfg.image_size, cfg.image_size),
            interpolation=transforms.InterpolationMode.BICUBIC,
        )
    ]
    if train and cfg.augment:
        steps += [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomApply(
                [transforms.RandomRotation(degrees=(90, 90))], p=0.5
            ),
        ]
    steps += [
        transforms.ToTensor(),
        transforms.Normalize(mean=list(cfg.normalize_mean), std=list(cfg.normalize_std)),
    ]
    return transforms.Compose(steps)


class GalaxyImageDataset:
    """Indexed view over the Hub dataset that yields ``(image_tensor, label)``.

    Indexing through an explicit ``indices`` array (rather than wrapping a
    pre-sliced dataset) keeps every tensor traceable back to its original row,
    which is what makes cached embeddings and predictions joinable.
    """

    def __init__(
        self, bundle: GalaxyBundle, indices: Sequence[int] | np.ndarray, transform
    ) -> None:
        self.bundle = bundle
        self.indices = np.asarray(indices, dtype=np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int):
        row = int(self.indices[position])
        sample = self.bundle.dataset[row]
        image = sample[self.bundle.image_column].convert("RGB")
        return self.transform(image), int(sample[self.bundle.label_column])


def make_loader(
    dataset,
    batch_size: int,
    shuffle: bool = False,
    num_workers: int = 0,
    seed: int = 42,
    pin_memory: bool = True,
    drop_last: bool = False,
):
    """DataLoader with a seeded generator and seeded workers."""
    import torch
    from torch.utils.data import DataLoader

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        generator=torch.Generator().manual_seed(seed) if shuffle else None,
        worker_init_fn=seed_worker if num_workers > 0 else None,
        persistent_workers=num_workers > 0,
    )


def class_weights(labels: np.ndarray, indices: np.ndarray | None = None) -> np.ndarray:
    """Inverse-frequency weights normalised to mean 1."""
    subset = labels if indices is None else labels[indices]
    counts = np.bincount(subset, minlength=NUM_CLASSES).astype(np.float64)
    counts[counts == 0] = 1.0
    weights = counts.sum() / (NUM_CLASSES * counts)
    return (weights / weights.mean()).astype(np.float32)
