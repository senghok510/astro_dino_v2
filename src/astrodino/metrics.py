"""Classification metrics, reports and the comparison table."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from . import CLASS_NAMES, NUM_CLASSES


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str] = CLASS_NAMES,
) -> dict[str, Any]:
    """Top-1 accuracy, macro-F1 and per-class precision/recall/F1.

    Macro-F1 is reported alongside accuracy throughout because GZ10 is strongly
    imbalanced (334 Cigar-shaped against 2,645 Round smooth), so accuracy alone
    hides collapse on the rare classes.
    """
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        f1_score,
        precision_recall_fscore_support,
    )

    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}")

    labels = np.arange(len(class_names))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        ),
        "n_samples": int(y_true.size),
        "per_class": [
            {
                "id": int(class_id),
                "class": class_names[class_id],
                "precision": float(precision[class_id]),
                "recall": float(recall[class_id]),
                "f1": float(f1[class_id]),
                "support": int(support[class_id]),
            }
            for class_id in labels
        ],
    }


def classification_text_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str] = CLASS_NAMES,
) -> str:
    from sklearn.metrics import classification_report

    return classification_report(
        y_true,
        y_pred,
        labels=np.arange(len(class_names)),
        target_names=list(class_names),
        digits=4,
        zero_division=0,
    )


def confusion_matrices(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = NUM_CLASSES,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(counts, row_normalised)`` confusion matrices."""
    from sklearn.metrics import confusion_matrix

    labels = np.arange(num_classes)
    counts = confusion_matrix(y_true, y_pred, labels=labels)
    normalized = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    return counts, np.nan_to_num(normalized)


def per_class_table(metrics: dict[str, Any]) -> str:
    from .utils import format_table

    return format_table(
        metrics["per_class"], ["id", "class", "precision", "recall", "f1", "support"]
    )


def comparison_table(results: list[dict[str, Any]]) -> str:
    """Render the headline method-vs-accuracy table."""
    from .utils import format_table

    rows = [
        {
            "method": r.get("method", r.get("name", "?")),
            "backbone": r.get("backbone", "-"),
            "trainable": f"{r['trainable_params']:,}" if r.get("trainable_params") else "-",
            "accuracy": r.get("accuracy"),
            "macro_f1": r.get("macro_f1"),
        }
        for r in results
    ]
    return format_table(rows, ["method", "backbone", "trainable", "accuracy", "macro_f1"])
