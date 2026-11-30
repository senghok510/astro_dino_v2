"""Every figure in the README, generated from run artefacts.

Each function takes already-computed arrays or metric dicts, never a model, so
figures can be regenerated from a finished run's JSON/NPZ without a GPU.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # figures are written to files, never shown interactively

import matplotlib.pyplot as plt
import numpy as np

from . import CLASS_NAMES, NUM_CLASSES
from .utils import get_logger

LOGGER = get_logger()

DPI = 150
# Colour-blind-safe qualitative palette (Okabe-Ito), extended to ten classes.
PALETTE = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7",
    "#56B4E9", "#F0E442", "#8C6BB1", "#999999", "#000000",
)


def _save(fig, path: str | Path, dpi: int = DPI) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    LOGGER.info("Wrote %s", path)
    return path


def plot_class_examples(
    bundle,
    path: str | Path,
    labels: np.ndarray | None = None,
    per_class: int = 1,
) -> Path:
    """One example galaxy per GZ10 class (paper figure 5)."""
    labels = bundle.labels if labels is None else labels
    rows = per_class
    fig, axes = plt.subplots(
        rows * 2, 5, figsize=(16, 7 * rows), squeeze=False
    )
    for slot in range(per_class):
        for class_id in range(NUM_CLASSES):
            ax = axes[slot * 2 + class_id // 5][class_id % 5]
            matches = np.flatnonzero(labels == class_id)
            if matches.size <= slot:
                ax.axis("off")
                continue
            ax.imshow(bundle.image(int(matches[slot])))
            ax.set_title(f"{class_id}: {CLASS_NAMES[class_id]}", fontsize=10)
            ax.axis("off")
    fig.suptitle("Galaxy Zoo 10 morphology classes (DESI Legacy Survey cutouts)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return _save(fig, path)


def plot_class_distribution(labels: np.ndarray, path: str | Path) -> Path:
    """Class imbalance, which is why macro-F1 is reported alongside accuracy."""
    counts = np.bincount(labels, minlength=NUM_CLASSES)
    order = np.argsort(counts)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(
        [f"{i}: {CLASS_NAMES[i]}" for i in order],
        counts[order],
        color=[PALETTE[i % len(PALETTE)] for i in order],
    )
    for y, value in enumerate(counts[order]):
        ax.text(value + max(counts) * 0.01, y, str(value), va="center", fontsize=9)
    ax.set_xlabel("Images")
    ax.set_title(f"GZ10 class distribution ({counts.sum():,} galaxies)")
    ax.set_xlim(0, max(counts) * 1.12)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, path)


def plot_training_curves(
    history: Sequence[dict[str, Any]], path: str | Path, title: str = ""
) -> Path:
    """Loss and accuracy/F1 against epoch, with the selected epoch marked."""
    epochs = [record["epoch"] for record in history]
    train_loss = [record["train_loss"] for record in history]
    val_loss = [record.get("val_loss") for record in history]
    train_accuracy = [record["train_accuracy"] for record in history]
    val_accuracy = [record.get("val_accuracy") for record in history]
    val_f1 = [record.get("val_macro_f1") for record in history]
    has_val = any(v is not None for v in val_accuracy)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].plot(epochs, train_loss, label="train", color=PALETTE[0])
    if any(v is not None for v in val_loss):
        axes[0].plot(epochs, val_loss, label="validation", color=PALETTE[1])
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy")
    axes[0].set_title("Loss")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, train_accuracy, label="train accuracy", color=PALETTE[0])
    if has_val:
        axes[1].plot(epochs, val_accuracy, label="val accuracy", color=PALETTE[1])
        axes[1].plot(epochs, val_f1, label="val macro-F1", color=PALETTE[2], linestyle="--")
        best = int(np.nanargmax(np.asarray(val_f1, dtype=float))) + 1
        axes[1].axvline(best, color="grey", linestyle=":", linewidth=1)
        axes[1].annotate(
            f"selected epoch {best}",
            xy=(best, np.nanmax(np.asarray(val_f1, dtype=float))),
            xytext=(4, -22),
            textcoords="offset points",
            fontsize=8,
            color="grey",
        )
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_title("Accuracy / macro-F1")
    axes[1].legend(frameon=False, loc="lower right")
    axes[1].grid(alpha=0.3)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    if title:
        fig.suptitle(title, fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
    else:
        fig.tight_layout()
    return _save(fig, path)


def plot_confusion_matrices(
    counts: np.ndarray,
    normalized: np.ndarray,
    path: str | Path,
    title: str = "",
) -> Path:
    """Counts and row-normalised confusion matrices side by side (paper figure 6)."""
    from sklearn.metrics import ConfusionMatrixDisplay

    fig, axes = plt.subplots(1, 2, figsize=(19, 8))
    ConfusionMatrixDisplay(confusion_matrix=counts, display_labels=list(CLASS_NAMES)).plot(
        ax=axes[0], cmap="Blues", colorbar=False, xticks_rotation=90, values_format="d"
    )
    axes[0].set_title("Test counts")

    ConfusionMatrixDisplay(confusion_matrix=normalized, display_labels=list(CLASS_NAMES)).plot(
        ax=axes[1], cmap="Blues", colorbar=False, xticks_rotation=90, values_format=".2f"
    )
    axes[1].images[0].set_clim(0, 1)
    axes[1].set_title("Normalised by true class (recall on the diagonal)")

    if title:
        fig.suptitle(title, fontsize=14)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
    else:
        fig.tight_layout()
    return _save(fig, path, dpi=140)


def plot_attention(result, path: str | Path, title: str = "") -> Path:
    """Per-head attention, mask and overlay for one galaxy (paper figure 4)."""
    n_heads = result.n_heads
    fig, axes = plt.subplots(n_heads, 4, figsize=(13, 3.1 * n_heads), squeeze=False)

    for head in range(n_heads):
        axes[head][0].imshow(result.image)
        axes[head][0].set_ylabel(f"Head {head + 1}", fontsize=11)
        if head == 0:
            axes[head][0].set_title("Input cutout")

        axes[head][1].imshow(result.attention_maps[head], cmap="inferno")
        if head == 0:
            axes[head][1].set_title("CLS attention")

        axes[head][2].imshow(result.masks[head], cmap="gray", vmin=0, vmax=1)
        axes[head][2].set_title(
            f"{100 * result.retained_mass[head]:.1f}% of attention mass",
            fontsize=9,
        )

        axes[head][3].imshow(result.image)
        overlay = np.zeros((*result.masks[head].shape, 4), dtype=np.float32)
        overlay[..., 0] = 1.0
        overlay[..., 3] = result.masks[head].astype(np.float32) * 0.45
        axes[head][3].imshow(overlay)
        if head == 0:
            axes[head][3].set_title("Mask overlay")

        for ax in axes[head]:
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(title or "DINO ViT-S/8 attention heads as naive segmentation", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    return _save(fig, path, dpi=130)


def plot_attention_consensus(results, path: str | Path, min_heads: int = 2) -> Path:
    """Cutout, mean attention and the multi-head consensus mask, one row per galaxy."""
    from .attention import consensus_mask

    results = list(results)
    fig, axes = plt.subplots(len(results), 3, figsize=(10, 3.4 * len(results)), squeeze=False)
    for row, result in enumerate(results):
        axes[row][0].imshow(result.image)
        axes[row][0].set_ylabel(
            f"index {result.index}" if result.index is not None else "", fontsize=10
        )
        axes[row][1].imshow(result.attention_maps.mean(axis=0), cmap="inferno")
        mask = consensus_mask(result, min_heads=min_heads)
        axes[row][2].imshow(result.image)
        overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
        overlay[..., 1] = 1.0
        overlay[..., 3] = mask.astype(np.float32) * 0.45
        axes[row][2].imshow(overlay)
        if row == 0:
            axes[row][0].set_title("Input cutout")
            axes[row][1].set_title("Mean attention (all heads)")
            axes[row][2].set_title(f"Consensus mask (>= {min_heads} heads)")
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    return _save(fig, path, dpi=130)


def plot_embedding_2d(
    features: np.ndarray,
    labels: np.ndarray,
    path: str | Path,
    method: str = "tsne",
    seed: int = 42,
    max_points: int = 4000,
    perplexity: float = 30.0,
) -> Path:
    """2D projection of the embeddings, coloured by label (paper figure 7).

    The notebooks never produced this figure even though the paper discusses it
    at length -- which classes separate in embedding space and which overlap.
    """
    from sklearn.decomposition import PCA

    features = np.asarray(features, dtype=np.float32)
    labels = np.asarray(labels)
    if features.shape[0] != labels.shape[0]:
        raise ValueError("features and labels must have the same number of rows")

    if features.shape[0] > max_points:
        from sklearn.model_selection import train_test_split

        keep, _ = train_test_split(
            np.arange(features.shape[0]),
            train_size=max_points,
            random_state=seed,
            stratify=labels,
        )
        features, labels = features[keep], labels[keep]

    if method == "tsne":
        from sklearn.manifold import TSNE

        # PCA first: t-SNE on 50 components is the standard, much faster recipe.
        pca = PCA(n_components=min(50, features.shape[1]), random_state=seed)
        reduced = pca.fit_transform(features)
        projection = TSNE(
            n_components=2,
            perplexity=min(perplexity, (len(reduced) - 1) / 3),
            init="pca",
            random_state=seed,
        ).fit_transform(reduced)
        subtitle = f"t-SNE (perplexity {perplexity:g}, {len(labels):,} galaxies)"
    elif method == "pca":
        projection = PCA(n_components=2, random_state=seed).fit_transform(features)
        subtitle = f"PCA ({len(labels):,} galaxies)"
    else:
        raise ValueError(f"method must be 'tsne' or 'pca', got {method!r}")

    fig, ax = plt.subplots(figsize=(9.5, 8))
    for class_id in range(NUM_CLASSES):
        mask = labels == class_id
        if not mask.any():
            continue
        ax.scatter(
            projection[mask, 0],
            projection[mask, 1],
            s=6,
            alpha=0.6,
            color=PALETTE[class_id % len(PALETTE)],
            label=f"{class_id}: {CLASS_NAMES[class_id]}",
            linewidths=0,
        )
    ax.set_title(f"DINOv2 embeddings of GZ10 galaxies\n{subtitle}", fontsize=12)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(
        markerscale=2.5, fontsize=8, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5)
    )
    fig.tight_layout()
    return _save(fig, path)


def plot_per_class_f1(
    runs: dict[str, dict[str, Any]],
    path: str | Path,
    title: str = "Per-class F1 by adaptation strategy",
) -> Path:
    """Grouped bars of per-class F1, sorted by the first run's support."""
    names = list(runs)
    first = runs[names[0]]["per_class"]
    support = np.asarray([row["support"] for row in first])
    order = np.argsort(-support)

    width = 0.8 / len(names)
    x = np.arange(NUM_CLASSES)
    fig, ax = plt.subplots(figsize=(12, 5))
    for slot, name in enumerate(names):
        values = np.asarray([row["f1"] for row in runs[name]["per_class"]])[order]
        ax.bar(
            x + slot * width - 0.4 + width / 2,
            values,
            width=width,
            label=name,
            color=PALETTE[slot % len(PALETTE)],
        )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{CLASS_NAMES[i]}\n(n={support[i]})" for i in order],
        rotation=45,
        ha="right",
        fontsize=8,
    )
    ax.set_ylabel("Test F1")
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, path)


def plot_method_comparison(
    results: Sequence[dict[str, Any]],
    path: str | Path,
    reference: dict[str, float] | None = None,
    title: str = "GZ10 morphology: Top-1 accuracy",
) -> Path:
    """Accuracy and macro-F1 per method, with paper reference lines."""
    labels = [r["method"] for r in results]
    accuracy = [r["accuracy"] for r in results]
    macro_f1 = [r.get("macro_f1") for r in results]

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(max(8, 1.8 * len(labels)), 5.2))
    ax.bar(x - 0.2, accuracy, width=0.4, label="Top-1 accuracy", color=PALETTE[0])
    ax.bar(x + 0.2, macro_f1, width=0.4, label="macro-F1", color=PALETTE[2])

    for xi, (acc, f1) in enumerate(zip(accuracy, macro_f1, strict=True)):
        ax.text(xi - 0.2, acc + 0.012, f"{acc:.3f}", ha="center", fontsize=8)
        if f1 is not None:
            ax.text(xi + 0.2, f1 + 0.012, f"{f1:.3f}", ha="center", fontsize=8)

    for slot, (name, value) in enumerate((reference or {}).items()):
        ax.axhline(
            value,
            linestyle="--",
            linewidth=1.2,
            color=PALETTE[(slot + 3) % len(PALETTE)],
            label=f"{name} ({value:.0%})",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    # Headroom keeps the legend clear of the tallest bar and its value label.
    ax.set_ylim(0, max(1.0, max(accuracy) + 0.28))
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, path)


def plot_validation_comparison(
    histories: dict[str, Sequence[dict[str, Any]]],
    path: str | Path,
    key: str = "val_macro_f1",
    selected: dict[str, int] | None = None,
    title: str = "Validation macro-F1 by adaptation strategy",
) -> Path:
    """Overlay several runs' validation curves and mark each selected epoch.

    Makes the overfitting story visible: the adapted runs peak early and then
    decline, which is exactly why the checkpoint is chosen on validation.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    for slot, (name, history) in enumerate(histories.items()):
        epochs = [record["epoch"] for record in history]
        values = [record.get(key) for record in history]
        if not any(v is not None for v in values):
            continue
        colour = PALETTE[slot % len(PALETTE)]
        ax.plot(epochs, values, label=name, color=colour, linewidth=1.8)
        best_epoch = (selected or {}).get(name)
        if best_epoch is None:
            best_epoch = epochs[int(np.nanargmax(np.asarray(values, dtype=float)))]
        best_value = dict(zip(epochs, values, strict=True))[best_epoch]
        ax.scatter([best_epoch], [best_value], color=colour, s=55, zorder=5, edgecolor="white")
        ax.annotate(
            f"epoch {best_epoch}\n{best_value:.3f}",
            xy=(best_epoch, best_value),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=8,
            color=colour,
        )
    ax.set_xlabel("Epoch")
    pretty = {"val_macro_f1": "Validation macro-F1", "val_accuracy": "Validation accuracy"}
    ax.set_ylabel(pretty.get(key, key))
    ax.set_title(title)
    ax.margins(y=0.14)  # headroom so the peak annotations clear the title
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, path)


def plot_training_loss_comparison(
    histories: dict[str, Sequence[dict[str, Any]]],
    path: str | Path,
    title: str = "Training loss by adaptation strategy",
) -> Path:
    """Training-loss curves on a log scale, where the adapted runs separate."""
    fig, ax = plt.subplots(figsize=(10, 5))
    for slot, (name, history) in enumerate(histories.items()):
        ax.plot(
            [record["epoch"] for record in history],
            [record["train_loss"] for record in history],
            label=name,
            color=PALETTE[slot % len(PALETTE)],
            linewidth=1.8,
        )
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy (log scale)")
    ax.set_title(title)
    ax.legend(frameon=False)
    ax.grid(alpha=0.3, which="both")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, path)
