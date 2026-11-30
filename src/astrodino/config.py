"""Typed, YAML-backed configuration for every AstroDINO experiment.

The notebooks kept their hyper-parameters as loose module-level globals that
were redefined in later cells (``EPOCHS``, ``HEAD_LR`` and friends appear more
than once with different values). Collecting them into one validated tree means
a run is fully described by a single file that is snapshotted next to its
results.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# Embedding width of each DINOv2 backbone exposed on torch.hub. The paper
# reports Top-1 accuracy for ViT-S/14 (67%) and ViT-L/14 (73%); the notebooks
# only ever ran ViT-S/14.
BACKBONE_EMBEDDING_DIMS: dict[str, int] = {
    "dinov2_vits14": 384,
    "dinov2_vitb14": 768,
    "dinov2_vitl14": 1024,
    "dinov2_vitg14": 1536,
}

ADAPTATION_MODES = ("frozen", "lastblock", "lora", "full")

# Revision of MultimodalUniverse/gz10 used for every number quoted in this
# repository. The notebooks resolved the dataset SHA at runtime, which silently
# re-pins the data whenever the Hub copy changes.
DEFAULT_DATASET_REVISION = "eed0f087b8e3eb3316d303a8244199c2667d46fb"


@dataclass
class DataConfig:
    """Dataset identity, preprocessing and how the three splits are drawn."""

    dataset_id: str = "MultimodalUniverse/gz10"
    revision: str | None = DEFAULT_DATASET_REVISION
    split: str = "train"
    image_column: str = "rgb_image"
    label_column: str = "gz10_label"
    image_size: int = 224
    # Paper section 5.2: "We split the dataset into 80% training and 20% test".
    test_size: float = 0.20
    # Carved out of the training portion so model selection never touches test.
    val_size: float = 0.20
    augment: bool = False
    # Stratified subsample used for smoke tests; None means the full 17,736.
    limit: int | None = None
    normalize_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    normalize_std: tuple[float, float, float] = (0.229, 0.224, 0.225)

    def __post_init__(self) -> None:
        if not 0.0 < self.test_size < 1.0:
            raise ValueError(f"test_size must be in (0, 1), got {self.test_size}")
        if not 0.0 <= self.val_size < 1.0:
            raise ValueError(f"val_size must be in [0, 1), got {self.val_size}")
        if self.image_size % 14 != 0:
            raise ValueError(
                f"image_size must be a multiple of the ViT/14 patch size, got {self.image_size}"
            )
        if self.limit is not None and self.limit < 50:
            raise ValueError(f"limit must be at least 50 images, got {self.limit}")


@dataclass
class ModelConfig:
    """Backbone choice, adaptation strategy and classifier head shape."""

    backbone: str = "dinov2_vits14"
    mode: str = "frozen"
    hidden_dim: int = 256
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.backbone not in BACKBONE_EMBEDDING_DIMS:
            raise ValueError(
                f"unknown backbone {self.backbone!r}; "
                f"choose from {sorted(BACKBONE_EMBEDDING_DIMS)}"
            )
        if self.mode not in ADAPTATION_MODES:
            raise ValueError(
                f"unknown mode {self.mode!r}; choose from {list(ADAPTATION_MODES)}"
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")

    @property
    def embedding_dim(self) -> int:
        return BACKBONE_EMBEDDING_DIMS[self.backbone]


@dataclass
class OptimConfig:
    """Optimiser and schedule. Defaults follow the paper's section 5.2."""

    epochs: int = 30
    batch_size: int = 64
    # Learning rate for the classifier head.
    head_lr: float = 1e-3
    # Learning rate for unfrozen backbone tensors (lastblock / full modes).
    backbone_lr: float = 1e-5
    weight_decay: float = 0.0
    label_smoothing: float = 0.0
    # "balanced" re-weights the loss by inverse class frequency, which helps the
    # rare Cigar-shaped and Disturbed classes. Off by default for paper parity.
    class_weights: str | None = None
    # Select the reported checkpoint on validation macro-F1 or accuracy.
    select_metric: str = "macro_f1"
    early_stopping_patience: int | None = None

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.class_weights not in (None, "balanced"):
            raise ValueError(
                f"class_weights must be None or 'balanced', got {self.class_weights!r}"
            )
        if self.select_metric not in ("macro_f1", "accuracy", "loss"):
            raise ValueError(f"unknown select_metric {self.select_metric!r}")


@dataclass
class LoraConfig:
    """Low-rank adapters injected into attention projections.

    Not part of the original paper: an extra parameter-efficient baseline that
    reaches the paper's ViT-L/14 accuracy using the small backbone.
    """

    rank: int = 8
    alpha: float = 16.0
    lr: float = 1e-4
    # Which of the fused qkv projections receive an adapter.
    targets: tuple[str, ...] = ("q", "v")
    # Blocks counted from the end of the backbone: (1,) is the last block only.
    last_n_blocks: int = 1

    def __post_init__(self) -> None:
        if self.rank < 1:
            raise ValueError(f"rank must be >= 1, got {self.rank}")
        if self.alpha <= 0:
            raise ValueError(f"alpha must be positive, got {self.alpha}")
        if self.last_n_blocks < 1:
            raise ValueError(f"last_n_blocks must be >= 1, got {self.last_n_blocks}")
        unknown = set(self.targets) - {"q", "k", "v"}
        if unknown:
            raise ValueError(f"LoRA targets must be a subset of q/k/v, got {sorted(unknown)}")
        if not self.targets:
            raise ValueError("LoRA needs at least one target projection")


@dataclass
class AttentionConfig:
    """Section 5.1: unsupervised segmentation from DINO ViT-S/8 attention."""

    model: str = "dino_vits8"
    input_size: int = 224
    patch_size: int = 8
    # Keep the patches holding the top 40% of attention mass, i.e. discard the
    # bottom 0.6 of the cumulative distribution -- the paper's "0.6 threshold".
    cumulative_cutoff: float = 0.60
    image_indices: tuple[int, ...] = (0, 1, 2)

    def __post_init__(self) -> None:
        if not 0.0 < self.cumulative_cutoff < 1.0:
            raise ValueError(
                f"cumulative_cutoff must be in (0, 1), got {self.cumulative_cutoff}"
            )
        if self.input_size % self.patch_size != 0:
            raise ValueError(
                f"input_size {self.input_size} is not divisible by patch_size {self.patch_size}"
            )


@dataclass
class RunConfig:
    """Everything needed to reproduce one experiment."""

    name: str = "frozen_vits14"
    seed: int = 42
    device: str = "auto"
    num_workers: int = 4
    amp: bool = False
    deterministic: bool = True
    output_root: str = "runs"
    feature_cache_dir: str = ".cache/astrodino/features"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)
    attention: AttentionConfig = field(default_factory=AttentionConfig)

    def __post_init__(self) -> None:
        if self.num_workers < 0:
            raise ValueError(f"num_workers must be >= 0, got {self.num_workers}")

    @property
    def run_dir(self) -> Path:
        return Path(self.output_root) / self.name

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))
        return path

    def __str__(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)


_SECTIONS = {
    "data": DataConfig,
    "model": ModelConfig,
    "optim": OptimConfig,
    "lora": LoraConfig,
    "attention": AttentionConfig,
}

# Fields declared as tuples so YAML lists and CLI strings round-trip correctly.
_TUPLE_FIELDS = {
    ("data", "normalize_mean"),
    ("data", "normalize_std"),
    ("lora", "targets"),
    ("attention", "image_indices"),
}


def _coerce(value: Any, annotation: Any) -> Any:
    """Best-effort cast of a YAML/CLI scalar onto a dataclass field type."""
    text = str(annotation)
    if value is None or value == "none" or value == "None":
        return None if "None" in text else value
    # Tuple fields must be handled before the scalar branches, because a type
    # like ``tuple[float, float, float]`` also contains the substring "float".
    if "tuple" in text or "Sequence" in text:
        if isinstance(value, str):
            parts: Iterable[str] = (p for p in value.replace(",", " ").split() if p)
        else:
            parts = value
        if "float" in text:
            return tuple(float(p) for p in parts)
        if "int" in text:
            return tuple(int(p) for p in parts)
        return tuple(str(p) for p in parts)
    if "bool" in text:
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in {"1", "true", "yes", "on"}
    if "int" in text and "float" not in text:
        return int(value)
    if "float" in text:
        return float(value)
    return value


def build_config(payload: dict[str, Any] | None = None) -> RunConfig:
    """Build a :class:`RunConfig` from a nested plain-dict payload."""
    payload = dict(payload or {})
    sections: dict[str, Any] = {}
    for key, cls in _SECTIONS.items():
        raw = payload.pop(key, None) or {}
        if not isinstance(raw, dict):
            raise TypeError(f"config section {key!r} must be a mapping, got {type(raw).__name__}")
        known = {f.name: f for f in dataclasses.fields(cls)}
        unknown = set(raw) - set(known)
        if unknown:
            raise ValueError(f"unknown keys in config section {key!r}: {sorted(unknown)}")
        sections[key] = cls(
            **{k: _coerce(v, known[k].type) for k, v in raw.items()}
        )
    known_run = {f.name: f for f in dataclasses.fields(RunConfig) if f.name not in _SECTIONS}
    unknown = set(payload) - set(known_run)
    if unknown:
        raise ValueError(f"unknown top-level config keys: {sorted(unknown)}")
    top = {k: _coerce(v, known_run[k].type) for k, v in payload.items()}
    return RunConfig(**top, **sections)


def load_config(
    path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> RunConfig:
    """Load a YAML config, then apply ``section.key=value`` overrides."""
    payload: dict[str, Any] = {}
    if path is not None:
        loaded = yaml.safe_load(Path(path).read_text()) or {}
        if not isinstance(loaded, dict):
            raise TypeError(f"{path} must contain a YAML mapping")
        payload = loaded
    # Null values are meaningful here (e.g. ``optim.class_weights=None`` from
    # ``--class-weights none``), so they are applied rather than skipped.
    for dotted, value in (overrides or {}).items():
        head, _, tail = dotted.partition(".")
        if tail:
            payload.setdefault(head, {})
            if not isinstance(payload[head], dict):
                raise TypeError(f"cannot override {dotted!r}: {head!r} is not a section")
            payload[head][tail] = value
        else:
            payload[head] = value
    return build_config(payload)
