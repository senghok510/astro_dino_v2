"""The experiment stages, one function per CLI subcommand.

Every stage writes its artefacts into ``runs/<name>/``: the resolved config, an
environment snapshot, metrics JSON, per-epoch history, test predictions and
figures. That directory is the unit of reproducibility -- it records what ran,
on what data, with which library versions, and what came out.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import CLASS_NAMES
from .config import RunConfig
from .data import (
    GalaxyBundle,
    GalaxyImageDataset,
    Splits,
    build_transform,
    class_weights,
    load_galaxies,
    make_loader,
    make_splits,
    split_summary,
    subsample,
)
from .engine import build_criterion, evaluate, fit
from .features import FeatureSet, free_memory, load_or_extract
from .metrics import (
    classification_text_report,
    comparison_table,
    confusion_matrices,
)
from .models import build_model, build_optimizer, new_head_state, trainable_parameter_names
from .utils import (
    count_parameters,
    describe_device,
    environment_snapshot,
    get_logger,
    read_json,
    resolve_device,
    set_seed,
    write_json,
)

LOGGER = get_logger()

# Paper table 1: Top-1 accuracy of the two DINOv2 models the authors evaluated,
# plus the strongest supervised baseline they quote from the Multimodal
# Universe paper. Used as reference lines in figures, never as a target to tune.
PAPER_REFERENCE = {
    "DINOv2 ViT-S/14 (paper)": 0.67,
    "DINOv2 ViT-L/14 (paper)": 0.73,
}
PAPER_BASELINES = {
    "EfficientNetB0 (no pretraining)": 0.81,
    "ConvNext-nano (no pretraining)": 0.76,
    "ResNet-18 (no pretraining)": 0.74,
    "DenseNet121 (no pretraining)": 0.73,
    "ConvNext-nano (Galaxy Zoo pretrained)": 0.90,
}


def prepare_run(cfg: RunConfig) -> tuple[Path, object]:
    """Create the run directory, seed everything and snapshot the environment."""
    from .utils import setup_logging

    setup_logging()
    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed, deterministic=cfg.deterministic)
    device = resolve_device(cfg.device)
    LOGGER.info("Run %r | device %s (%s)", cfg.name, device, describe_device(device))
    cfg.save(run_dir / "config.yaml")
    write_json(run_dir / "environment.json", environment_snapshot())
    return run_dir, device


def load_data(cfg: RunConfig) -> tuple[GalaxyBundle, Splits]:
    """Load GZ10 and draw the (optionally subsampled) stratified splits."""
    bundle = load_galaxies(cfg.data)
    pool = None
    if cfg.data.limit is not None and cfg.data.dataset_id != "synthetic":
        pool = subsample(bundle.labels, cfg.data.limit, cfg.seed)
        LOGGER.info("Subsampled to %d images for a smoke run", len(pool))
    splits = make_splits(
        bundle.labels,
        test_size=cfg.data.test_size,
        val_size=cfg.data.val_size,
        seed=cfg.seed,
        indices=pool,
    )
    LOGGER.info("Splits: %s", splits.sizes)
    return bundle, splits


# --------------------------------------------------------------------------- #
# Stage: explore
# --------------------------------------------------------------------------- #
def run_explore(cfg: RunConfig, figures_dir: Path | None = None) -> dict[str, Any]:
    """Dataset statistics and the class-example / class-balance figures."""
    from . import plots

    run_dir, _ = prepare_run(cfg)
    figures_dir = Path(figures_dir) if figures_dir else run_dir / "figures"
    bundle, splits = load_data(cfg)

    print(split_summary(bundle.labels, splits))
    plots.plot_class_examples(bundle, figures_dir / "class_examples.png")
    plots.plot_class_distribution(bundle.labels, figures_dir / "class_distribution.png")
    splits.save(run_dir / "splits.npz")

    payload = {
        "provenance": bundle.provenance(),
        "splits": splits.sizes,
        "class_names": list(CLASS_NAMES),
        "example_image_size": list(bundle.image(0).size),
    }
    write_json(run_dir / "dataset.json", payload)
    return payload


# --------------------------------------------------------------------------- #
# Stage: extract
# --------------------------------------------------------------------------- #
def run_extract(cfg: RunConfig, force: bool = False) -> FeatureSet:
    """Cache frozen DINOv2 embeddings for the whole dataset."""
    run_dir, device = prepare_run(cfg)
    bundle, _ = load_data(cfg)
    started = time.time()
    feature_set = load_or_extract(
        bundle,
        cfg.data,
        cfg.model,
        device=device,
        cache_dir=cfg.feature_cache_dir,
        batch_size=max(cfg.optim.batch_size // 2, 8),
        num_workers=cfg.num_workers,
        amp=cfg.amp,
        seed=cfg.seed,
        force=force,
    )
    write_json(
        run_dir / "features.json",
        {
            "shape": list(feature_set.features.shape),
            "fingerprint": feature_set.fingerprint,
            "metadata": feature_set.metadata,
            "seconds": round(time.time() - started, 1),
        },
    )
    LOGGER.info("Embeddings ready: %s", feature_set.features.shape)
    return feature_set


# --------------------------------------------------------------------------- #
# Stage: train
# --------------------------------------------------------------------------- #
def run_train(cfg: RunConfig, figures_dir: Path | None = None) -> dict[str, Any]:
    """Train the classifier for ``cfg.model.mode`` and evaluate once on test.

    ``mode='frozen'`` trains on cached embeddings (paper section 5.2); the other
    modes stream images through the backbone.
    """
    from . import plots

    run_dir, device = prepare_run(cfg)
    figures_dir = Path(figures_dir) if figures_dir else run_dir / "figures"
    bundle, splits = load_data(cfg)
    splits.save(run_dir / "splits.npz")

    head_state = new_head_state(cfg.model, cfg.seed)
    set_seed(cfg.seed, deterministic=cfg.deterministic)

    weights = class_weights(bundle.labels, splits.train) if cfg.optim.class_weights else None
    criterion = build_criterion(cfg.optim, weights, device)

    if cfg.model.mode == "frozen":
        feature_set = load_or_extract(
            bundle,
            cfg.data,
            cfg.model,
            device=device,
            cache_dir=cfg.feature_cache_dir,
            batch_size=max(cfg.optim.batch_size // 2, 8),
            num_workers=cfg.num_workers,
            amp=cfg.amp,
            seed=cfg.seed,
        )

        def make(indices, train: bool):
            return make_loader(
                feature_set.tensor_dataset(indices),
                batch_size=cfg.optim.batch_size,
                shuffle=train,
                num_workers=0,  # embeddings are already in memory
                seed=cfg.seed,
                pin_memory=torch.device(str(device)).type == "cuda",
            )
    else:
        transforms_by_split = {
            True: build_transform(cfg.data, train=True),
            False: build_transform(cfg.data, train=False),
        }

        def make(indices, train: bool):
            return make_loader(
                GalaxyImageDataset(bundle, indices, transforms_by_split[train]),
                batch_size=cfg.optim.batch_size,
                shuffle=train,
                num_workers=cfg.num_workers,
                seed=cfg.seed,
                pin_memory=torch.device(str(device)).type == "cuda",
            )

    train_loader = make(splits.train, train=True)
    val_loader = make(splits.val, train=False) if len(splits.val) else None
    test_loader = make(splits.test, train=False)

    model = build_model(cfg.model, head_state=head_state, lora=cfg.lora, device=device)
    trainable, total = count_parameters(model)
    LOGGER.info(
        "mode=%s | trainable %s / %s parameters (%.3f%%)",
        cfg.model.mode,
        f"{trainable:,}",
        f"{total:,}",
        100 * trainable / max(total, 1),
    )
    write_json(
        run_dir / "trainable_parameters.json",
        {
            "mode": cfg.model.mode,
            "trainable": trainable,
            "total": total,
            "trainable_fraction": trainable / max(total, 1),
            "names": trainable_parameter_names(model),
        },
    )

    optimizer = build_optimizer(model, cfg.model, cfg.optim, cfg.lora)
    if val_loader is None:
        LOGGER.warning(
            "data.val_size is 0, so the last epoch is reported with no model selection"
        )

    started = time.time()
    fit_result = fit(
        model,
        optimizer,
        train_loader,
        val_loader,
        criterion,
        device,
        cfg.optim,
        name=cfg.name,
        run_dir=run_dir,
        amp=cfg.amp,
    )
    train_seconds = time.time() - started

    # The test split is touched exactly once, after checkpoint selection.
    test = evaluate(model, test_loader, device, criterion=criterion, progress=True, desc="test")

    report = classification_text_report(test["targets"], test["predictions"])
    print(f"\nTest accuracy: {test['accuracy']:.4f}   macro-F1: {test['macro_f1']:.4f}")
    print(report)
    (run_dir / "classification_report.txt").write_text(report)

    counts, normalized = confusion_matrices(test["targets"], test["predictions"])
    np.savez(
        run_dir / "test_predictions.npz",
        indices=splits.test,
        targets=test["targets"],
        predictions=test["predictions"],
        probabilities=test["probabilities"],
        confusion_counts=counts,
    )

    label = f"{cfg.model.backbone} / {cfg.model.mode}"
    plots.plot_training_curves(
        fit_result.history_dicts(), figures_dir / "training_curves.png", title=label
    )
    plots.plot_confusion_matrices(
        counts, normalized, figures_dir / "confusion_matrices.png", title=label
    )

    payload = {
        "name": cfg.name,
        "method": label,
        "backbone": cfg.model.backbone,
        "mode": cfg.model.mode,
        "accuracy": test["accuracy"],
        "balanced_accuracy": test["balanced_accuracy"],
        "macro_f1": test["macro_f1"],
        "weighted_f1": test["weighted_f1"],
        "per_class": test["per_class"],
        "best_epoch": fit_result.best_epoch,
        "best_val_score": fit_result.best_score,
        "select_metric": cfg.optim.select_metric,
        "trainable_params": trainable,
        "total_params": total,
        "train_seconds": round(train_seconds, 1),
        "splits": splits.sizes,
        "provenance": bundle.provenance(),
        "paper_reference": PAPER_REFERENCE,
        "config": cfg.to_dict(),
    }
    write_json(run_dir / "metrics.json", payload)
    LOGGER.info("Wrote %s", run_dir / "metrics.json")

    del model
    free_memory()
    return payload


# --------------------------------------------------------------------------- #
# Stage: attention
# --------------------------------------------------------------------------- #
def run_attention(cfg: RunConfig, figures_dir: Path | None = None) -> dict[str, Any]:
    """Section 5.1: DINO ViT-S/8 attention maps and naive segmentation masks."""
    from . import plots
    from .attention import extract_attention
    from .backbones import load_dino_vits8

    run_dir, device = prepare_run(cfg)
    figures_dir = Path(figures_dir) if figures_dir else run_dir / "figures"
    bundle, _ = load_data(cfg)

    model = load_dino_vits8(device=device)
    results = []
    summaries = []

    for index in cfg.attention.image_indices:
        if index >= len(bundle):
            LOGGER.warning("Skipping index %d: dataset has %d images", index, len(bundle))
            continue
        result = extract_attention(
            model, bundle.image(index), cfg.attention, cfg.data, device, index=index
        )
        results.append(result)
        summaries.append(result.summary())
        result.save(run_dir / f"attention_{index}.npz")
        plots.plot_attention(
            result,
            figures_dir / f"attention_galaxy_{index}.png",
            title=(
                f"Galaxy {index} ({CLASS_NAMES[int(bundle.labels[index])]}) "
                f"- DINO ViT-S/8 attention, top "
                f"{100 * (1 - cfg.attention.cumulative_cutoff):.0f}% of attention mass"
            ),
        )
        LOGGER.info(
            "index %d | retained mass per head %s",
            index,
            np.round(result.retained_mass, 4).tolist(),
        )

    if results:
        plots.plot_attention_consensus(results, figures_dir / "attention_consensus.png")

    payload = {
        "model": cfg.attention.model,
        "patch_size": cfg.attention.patch_size,
        "input_size": cfg.attention.input_size,
        "cumulative_cutoff": cfg.attention.cumulative_cutoff,
        "results": summaries,
    }
    write_json(run_dir / "attention.json", payload)

    del model
    free_memory()
    return payload


# --------------------------------------------------------------------------- #
# Stage: embed (t-SNE / PCA)
# --------------------------------------------------------------------------- #
def run_embed(
    cfg: RunConfig,
    method: str = "tsne",
    max_points: int = 4000,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Paper figure 7: a 2D projection of the frozen embeddings by class.

    Also reports a k-NN accuracy on the raw embeddings, which measures how much
    class structure exists before any classifier is trained.
    """
    from sklearn.neighbors import KNeighborsClassifier

    from . import plots

    run_dir, device = prepare_run(cfg)
    figures_dir = Path(figures_dir) if figures_dir else run_dir / "figures"
    bundle, splits = load_data(cfg)

    feature_set = load_or_extract(
        bundle,
        cfg.data,
        cfg.model,
        device=device,
        cache_dir=cfg.feature_cache_dir,
        batch_size=max(cfg.optim.batch_size // 2, 8),
        num_workers=cfg.num_workers,
        amp=cfg.amp,
        seed=cfg.seed,
    )

    pool = np.concatenate([splits.train, splits.val, splits.test])
    plots.plot_embedding_2d(
        feature_set.features[pool],
        feature_set.labels[pool],
        figures_dir / f"embeddings_{method}.png",
        method=method,
        seed=cfg.seed,
        max_points=max_points,
    )

    x_train, y_train = feature_set.subset(np.concatenate([splits.train, splits.val]))
    x_test, y_test = feature_set.subset(splits.test)
    knn = KNeighborsClassifier(n_neighbors=20, weights="distance").fit(x_train, y_train)
    from .metrics import classification_metrics

    knn_metrics = classification_metrics(y_test, knn.predict(x_test))

    LOGGER.info(
        "k-NN (k=20) on raw embeddings | accuracy %.4f macro-F1 %.4f",
        knn_metrics["accuracy"],
        knn_metrics["macro_f1"],
    )
    payload = {
        "method": method,
        "backbone": cfg.model.backbone,
        "knn_k": 20,
        "knn_accuracy": knn_metrics["accuracy"],
        "knn_macro_f1": knn_metrics["macro_f1"],
        "knn_per_class": knn_metrics["per_class"],
    }
    write_json(run_dir / f"embeddings_{method}.json", payload)
    return payload


# --------------------------------------------------------------------------- #
# Stage: report
# --------------------------------------------------------------------------- #
def collect_runs(output_root: str | Path) -> list[dict[str, Any]]:
    """Read every ``runs/*/metrics.json`` written by :func:`run_train`."""
    runs = []
    for path in sorted(Path(output_root).glob("*/metrics.json")):
        try:
            runs.append(read_json(path))
        except (OSError, ValueError) as error:  # pragma: no cover
            LOGGER.warning("Skipping unreadable %s: %s", path, error)
    return runs


def run_report(
    output_root: str | Path = "runs",
    figures_dir: str | Path = "results/figures",
    results_path: str | Path = "results/summary.json",
) -> dict[str, Any]:
    """Aggregate all finished runs into one table and two comparison figures."""
    from . import plots
    from .utils import setup_logging

    setup_logging()
    runs = collect_runs(output_root)
    if not runs:
        raise FileNotFoundError(
            f"no metrics.json found under {output_root}/; train a model first"
        )

    runs.sort(key=lambda r: r.get("accuracy", 0.0))
    table = comparison_table(runs)
    print(table)

    figures_dir = Path(figures_dir)
    plots.plot_method_comparison(
        runs, figures_dir / "method_comparison.png", reference=PAPER_REFERENCE
    )
    with_per_class = {r["method"]: r for r in runs if r.get("per_class")}
    if with_per_class:
        plots.plot_per_class_f1(with_per_class, figures_dir / "per_class_f1.png")

    payload = {
        "runs": [
            {
                key: run.get(key)
                for key in (
                    "name",
                    "method",
                    "backbone",
                    "mode",
                    "accuracy",
                    "balanced_accuracy",
                    "macro_f1",
                    "weighted_f1",
                    "best_epoch",
                    "trainable_params",
                    "total_params",
                    "train_seconds",
                )
            }
            for run in runs
        ],
        "paper_reference": PAPER_REFERENCE,
        "paper_baselines": PAPER_BASELINES,
        "table": table,
    }
    write_json(results_path, payload)
    (Path(results_path).parent / "summary.txt").write_text(table + "\n")
    return payload
