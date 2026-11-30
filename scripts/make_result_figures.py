#!/usr/bin/env python3
"""Rebuild the README figures from ``results/recorded_metrics.json``.

Separating "plot the numbers" from "produce the numbers" means the README
figures can be regenerated on any machine, with no GPU and no dataset, and that
every figure is traceable to a recorded run rather than hand-drawn.

    python scripts/extract_notebook_results.py   # numbers, from notebook outputs
    python scripts/make_result_figures.py        # figures, from those numbers

Figures that need raw predictions (the confusion matrices) or the images
themselves (class examples, attention maps) are rendered by the pipeline during
a real run; this script only builds the ones that follow from the metrics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401

from astrodino import plots
from astrodino.pipeline import PAPER_REFERENCE
from astrodino.utils import format_table, setup_logging

REPO = Path(__file__).resolve().parents[1]

# How each recorded run is labelled in the figures.
LABELS = {
    "probe_no_val": "Frozen + MLP (final epoch)",
    "frozen": "Frozen + MLP (val-selected)",
    "lastblock": "Last block + MLP",
    "lora": "LoRA (q,v) + MLP",
}
HISTORY_LABELS = {
    "frozen": "frozen head only",
    "last_block": "last block unfrozen",
    "lora_last_block": "LoRA rank 8 (q,v)",
}


def vit_block_params(dim: int = 384, mlp_ratio: int = 4) -> int:
    """Parameter count of one DINOv2 ViT block, as the architecture defines it.

    Cross-checks against the notebook's own printout: ViT-S/14 plus head plus
    rank-8 adapters totals 22,169,994 parameters, of which 113,418 train.
    """
    hidden = dim * mlp_ratio
    qkv = dim * 3 * dim + 3 * dim
    proj = dim * dim + dim
    fc1 = dim * hidden + hidden
    fc2 = hidden * dim + dim
    norms = 2 * (2 * dim)  # norm1 and norm2, weight and bias
    layer_scale = 2 * dim  # ls1.gamma and ls2.gamma
    return qkv + proj + fc1 + fc2 + norms + layer_scale


def head_params(embedding_dim: int = 384, hidden_dim: int = 256, classes: int = 10) -> int:
    return embedding_dim * hidden_dim + hidden_dim + hidden_dim * classes + classes


def lora_params(dim: int = 384, rank: int = 8, targets: int = 2) -> int:
    return 2 * targets * dim * rank  # an A and a B matrix per target projection


TRAINABLE_PARAMS = {
    "probe_no_val": head_params(),
    "frozen": head_params(),
    "lastblock": vit_block_params() + head_params(),
    "lora": lora_params() + head_params(),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", default=str(REPO / "results" / "recorded_metrics.json"))
    parser.add_argument("--figures-dir", default=str(REPO / "docs" / "figures"))
    args = parser.parse_args()
    setup_logging()

    payload = json.loads(Path(args.metrics).read_text())
    primary = payload["notebooks"][0]
    figures = Path(args.figures_dir)
    histories = primary["histories"]
    runs = primary["runs"]

    # 0. Class balance, from the counts the notebook printed when loading GZ10.
    counts = primary.get("class_counts")
    if counts:
        import numpy as np

        labels = np.repeat(np.arange(len(counts)), counts)
        plots.plot_class_distribution(labels, figures / "class_distribution.png")

    # 1. Probe training curves (paper section 5.2).
    if "probe_no_val" in histories:
        plots.plot_training_curves(
            histories["probe_no_val"],
            figures / "probe_training_curves.png",
            title="Frozen DINOv2 ViT-S/14 + MLP probe (paper section 5.2 settings)",
        )

    # 2. Validation curves for the three adaptation strategies.
    adaptation = {
        HISTORY_LABELS[name]: history
        for name, history in histories.items()
        if name in HISTORY_LABELS
    }
    if adaptation:
        selected = {
            HISTORY_LABELS[name]: entry["epoch"]
            for name, entry in primary.get("selected_epochs", {}).items()
            if name in HISTORY_LABELS
        }
        plots.plot_validation_comparison(
            adaptation, figures / "adaptation_validation_f1.png", selected=selected
        )
        plots.plot_training_loss_comparison(
            adaptation, figures / "adaptation_training_loss.png"
        )

    # 3. Headline comparison against the paper's reported accuracies.
    comparison = [
        {
            "method": LABELS[name],
            "backbone": "dinov2_vits14",
            "accuracy": run["accuracy"],
            "macro_f1": run["macro_f1"],
            "trainable_params": TRAINABLE_PARAMS.get(name),
        }
        for name, run in runs.items()
        if name in LABELS
    ]
    comparison.sort(key=lambda row: row["accuracy"])
    plots.plot_method_comparison(
        comparison,
        figures / "method_comparison.png",
        reference=PAPER_REFERENCE,
        title="GZ10 morphology: this reproduction vs the paper's reported accuracy",
    )

    # 4. Per-class F1, for the runs whose classification report was recorded.
    per_class = {
        LABELS[name]: {"per_class": run["per_class"]}
        for name, run in runs.items()
        if name in LABELS and run.get("per_class")
    }
    if len(per_class) >= 1:
        plots.plot_per_class_f1(
            per_class,
            figures / "per_class_f1.png",
            title="Per-class test F1 (classes ordered by support)",
        )

    table = format_table(
        [
            {
                "method": row["method"],
                "trainable": f"{row['trainable_params']:,}" if row["trainable_params"] else "-",
                "accuracy": row["accuracy"],
                "macro_f1": row["macro_f1"],
            }
            for row in reversed(comparison)
        ],
        ["method", "trainable", "accuracy", "macro_f1"],
    )
    print("\n" + table)
    (Path(args.metrics).parent / "recorded_summary.txt").write_text(table + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
