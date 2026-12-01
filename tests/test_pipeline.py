"""End-to-end stage tests on synthetic data with a stub backbone.

These are the tests that prove the refactored notebook code actually runs: each
stage is driven exactly as the CLI drives it, and the artefacts it promises are
checked on disk.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from astrodino import NUM_CLASSES
from astrodino.pipeline import (
    collect_runs,
    run_attention,
    run_embed,
    run_explore,
    run_extract,
    run_report,
    run_train,
)
from astrodino.utils import read_json


def test_explore_writes_stats_and_figures(smoke_config):
    payload = run_explore(smoke_config)
    run_dir = smoke_config.run_dir
    assert payload["provenance"]["n_images"] == 120
    assert sum(payload["splits"].values()) == 120
    assert (run_dir / "figures" / "class_examples.png").exists()
    assert (run_dir / "figures" / "class_distribution.png").exists()
    assert (run_dir / "splits.npz").exists()
    # The run directory is self-describing.
    assert (run_dir / "config.yaml").exists()
    assert read_json(run_dir / "environment.json")["torch"]


def test_extract_caches_embeddings_and_reuses_them(smoke_config, stub_backbone, caplog):
    first = run_extract(smoke_config)
    assert first.features.shape == (120, 384)
    assert first.labels.shape == (120,)
    assert np.isfinite(first.features).all()

    cached = list((smoke_config.run_dir.parent.parent / "cache").glob("*.npz"))
    assert len(cached) == 1

    second = run_extract(smoke_config)
    assert np.array_equal(first.features, second.features)
    assert second.fingerprint == first.fingerprint


def test_cache_fingerprint_changes_with_preprocessing(smoke_config, stub_backbone):
    run_extract(smoke_config)
    other_data = dataclasses.replace(smoke_config.data, image_size=42)
    changed = dataclasses.replace(smoke_config, data=other_data)
    assert run_extract(changed).fingerprint != run_extract(smoke_config).fingerprint


def test_cache_fingerprint_distinguishes_every_pooling_mode():
    """Regression: pooling and depth change the embeddings, so they must change
    the cache key. They are not implied by embedding_dim -- cls and patch_mean
    share a width, and cls_patch at one layer matches cls at two -- so keying on
    width alone silently served one mode's features for another."""
    from astrodino.config import DataConfig, ModelConfig
    from astrodino.data import load_galaxies
    from astrodino.features import cache_metadata, fingerprint

    data = DataConfig(dataset_id="synthetic", revision=None, limit=60, image_size=56)
    bundle = load_galaxies(data)

    digests = {}
    for pooling in ("cls", "patch_mean", "cls_patch"):
        for layers in (1, 2):
            model = ModelConfig(
                backbone="dinov2_vits14", pooling=pooling, n_last_layers=layers
            )
            digests[(pooling, layers)] = fingerprint(cache_metadata(bundle, data, model))

    assert len(set(digests.values())) == len(digests), (
        "cache fingerprints collided across pooling modes: "
        f"{sorted((k, v) for k, v in digests.items())}"
    )
    # The specific pairs that used to collide.
    assert digests[("cls", 1)] != digests[("patch_mean", 1)]
    assert digests[("cls_patch", 1)] != digests[("cls", 2)]


def test_cache_fingerprint_distinguishes_backbones():
    from astrodino.config import DataConfig, ModelConfig
    from astrodino.data import load_galaxies
    from astrodino.features import cache_metadata, fingerprint

    data = DataConfig(dataset_id="synthetic", revision=None, limit=60, image_size=224)
    bundle = load_galaxies(data)
    digests = {
        name: fingerprint(cache_metadata(bundle, data, ModelConfig(backbone=name)))
        for name in ("dinov2_vits14", "dinov3_vits16", "dinov2_vitl14", "dinov3_vitl16")
    }
    # dinov2_vits14 and dinov3_vits16 are both 384-d: only the name and patch
    # size tell them apart.
    assert len(set(digests.values())) == 4


def test_train_frozen_probe_writes_every_artefact(smoke_config, stub_backbone):
    payload = run_train(smoke_config)
    run_dir = smoke_config.run_dir

    assert 0.0 <= payload["accuracy"] <= 1.0
    assert payload["mode"] == "frozen"
    assert payload["best_epoch"] in (1, 2)
    assert len(payload["per_class"]) == NUM_CLASSES
    assert payload["trainable_params"] > 0
    # Provenance and the paper reference travel with the metrics.
    assert payload["provenance"]["dataset_id"] == "synthetic"
    assert payload["paper_reference"]["DINOv2 ViT-S/14 (paper)"] == 0.67

    for name in (
        "metrics.json",
        "classification_report.txt",
        "test_predictions.npz",
        "config.yaml",
        "splits.npz",
        "trainable_parameters.json",
    ):
        assert (run_dir / name).exists(), name
    assert (run_dir / "figures" / "training_curves.png").exists()
    assert (run_dir / "figures" / "confusion_matrices.png").exists()

    with np.load(run_dir / "test_predictions.npz") as handle:
        assert handle["targets"].shape == handle["predictions"].shape
        assert handle["indices"].shape == handle["targets"].shape
        assert handle["confusion_counts"].shape == (NUM_CLASSES, NUM_CLASSES)


def test_train_is_reproducible(smoke_config, stub_backbone):
    first = run_train(smoke_config)
    second = run_train(smoke_config)
    assert first["accuracy"] == pytest.approx(second["accuracy"])
    assert first["macro_f1"] == pytest.approx(second["macro_f1"])


def test_selected_epoch_comes_from_validation_not_test(smoke_config, stub_backbone):
    """The reported epoch must be the argmax of the validation curve."""
    payload = run_train(smoke_config)
    history = read_json(smoke_config.run_dir / f"{smoke_config.name}_history.json")
    val_scores = [record["val_macro_f1"] for record in history]
    assert payload["select_metric"] == "macro_f1"
    assert payload["best_epoch"] == int(np.argmax(val_scores)) + 1
    assert payload["best_val_score"] == pytest.approx(max(val_scores))

    with np.load(smoke_config.run_dir / "splits.npz") as handle:
        train_rows, val_rows, test_rows = handle["train"], handle["val"], handle["test"]
    assert not set(test_rows) & set(train_rows)
    assert not set(test_rows) & set(val_rows)


@pytest.mark.parametrize("mode", ["lastblock", "lora"])
def test_adaptation_modes_train_end_to_end(smoke_config, stub_backbone, mode):
    cfg = dataclasses.replace(
        smoke_config,
        name=f"smoke_{mode}",
        model=dataclasses.replace(smoke_config.model, mode=mode),
    )
    payload = run_train(cfg)
    assert payload["mode"] == mode
    assert payload["trainable_params"] < payload["total_params"]
    assert (cfg.run_dir / "metrics.json").exists()


def test_lora_trains_fewer_parameters_than_the_last_block(smoke_config, stub_backbone):
    results = {}
    for mode in ("lastblock", "lora"):
        cfg = dataclasses.replace(
            smoke_config,
            name=f"cmp_{mode}",
            model=dataclasses.replace(smoke_config.model, mode=mode),
        )
        results[mode] = run_train(cfg)["trainable_params"]
    assert results["lora"] < results["lastblock"]


def test_balanced_class_weights_run(smoke_config, stub_backbone):
    cfg = dataclasses.replace(
        smoke_config,
        name="smoke_balanced",
        optim=dataclasses.replace(smoke_config.optim, class_weights="balanced"),
    )
    assert run_train(cfg)["accuracy"] >= 0.0


def test_attention_stage_writes_maps_and_figures(smoke_config, stub_dino_vits8):
    payload = run_attention(smoke_config)
    run_dir = smoke_config.run_dir
    assert len(payload["results"]) == 2
    for entry in payload["results"]:
        assert len(entry["retained_attention_mass"]) == 6
        # The paper's 0.6 cutoff keeps roughly 40% of the mass.
        assert all(0.3 < mass < 0.55 for mass in entry["retained_attention_mass"])
    assert (run_dir / "attention_0.npz").exists()
    assert (run_dir / "figures" / "attention_galaxy_0.png").exists()
    assert (run_dir / "figures" / "attention_consensus.png").exists()


def test_attention_skips_out_of_range_indices(smoke_config, stub_dino_vits8):
    cfg = dataclasses.replace(
        smoke_config,
        attention=dataclasses.replace(smoke_config.attention, image_indices=(0, 99999)),
    )
    assert len(run_attention(cfg)["results"]) == 1


@pytest.mark.parametrize("method", ["pca", "tsne"])
def test_embed_stage_projects_and_probes(smoke_config, stub_backbone, method):
    payload = run_embed(smoke_config, method=method, max_points=100)
    assert 0.0 <= payload["knn_accuracy"] <= 1.0
    assert (smoke_config.run_dir / "figures" / f"embeddings_{method}.png").exists()
    assert (smoke_config.run_dir / f"embeddings_{method}.json").exists()


def test_report_aggregates_runs(smoke_config, stub_backbone, tmp_path):
    for mode in ("frozen", "lora"):
        cfg = dataclasses.replace(
            smoke_config,
            name=f"rep_{mode}",
            model=dataclasses.replace(smoke_config.model, mode=mode),
        )
        run_train(cfg)

    output_root = smoke_config.run_dir.parent
    assert len(collect_runs(output_root)) == 2

    figures = tmp_path / "figures"
    payload = run_report(
        output_root=output_root,
        figures_dir=figures,
        results_path=tmp_path / "summary.json",
    )
    assert len(payload["runs"]) == 2
    assert (figures / "method_comparison.png").exists()
    assert (figures / "per_class_f1.png").exists()
    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "summary.txt").exists()
    # Runs are ordered by accuracy so the table reads bottom-up.
    accuracies = [r["accuracy"] for r in payload["runs"]]
    assert accuracies == sorted(accuracies)


def test_report_without_runs_is_an_explicit_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="no metrics.json"):
        run_report(
            output_root=tmp_path / "empty",
            figures_dir=tmp_path,
            results_path=tmp_path / "s.json",
        )
