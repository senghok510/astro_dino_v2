"""Splits, transforms and the dataset wrapper."""

from __future__ import annotations

import numpy as np
import pytest

from astrodino import NUM_CLASSES
from astrodino.config import DataConfig
from astrodino.data import (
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


@pytest.fixture
def bundle():
    return load_galaxies(DataConfig(dataset_id="synthetic", revision=None, limit=200))


def test_synthetic_bundle_covers_every_class(bundle):
    assert len(bundle) == 200
    assert bundle.class_counts().sum() == 200
    assert (bundle.class_counts() > 0).all()
    assert bundle.image(0).mode == "RGB"


def test_synthetic_bundle_is_deterministic():
    first = load_galaxies(DataConfig(dataset_id="synthetic", revision=None, limit=60))
    second = load_galaxies(DataConfig(dataset_id="synthetic", revision=None, limit=60))
    assert np.array_equal(first.labels, second.labels)
    assert np.array_equal(np.asarray(first.image(3)), np.asarray(second.image(3)))


def test_splits_are_disjoint_and_sized(bundle):
    splits = make_splits(bundle.labels, test_size=0.2, val_size=0.2, seed=42)
    assert splits.sizes["test"] == 40
    assert splits.sizes["val"] == 32
    assert splits.sizes["train"] == 128
    combined = np.concatenate([splits.train, splits.val, splits.test])
    assert len(np.unique(combined)) == len(bundle)


def test_splits_reject_overlap():
    with pytest.raises(ValueError, match="overlap"):
        Splits(train=np.array([0, 1]), val=np.array([1, 2]), test=np.array([3]))


def test_splits_are_stable_across_seeds_and_modes(bundle):
    a = make_splits(bundle.labels, 0.2, 0.2, seed=42)
    b = make_splits(bundle.labels, 0.2, 0.2, seed=42)
    assert np.array_equal(a.test, b.test)
    c = make_splits(bundle.labels, 0.2, 0.2, seed=43)
    assert not np.array_equal(a.test, c.test)


def test_test_split_is_identical_whatever_the_val_size(bundle):
    """The headline comparison only holds if every mode shares one test set."""
    with_val = make_splits(bundle.labels, 0.2, 0.2, seed=42)
    without_val = make_splits(bundle.labels, 0.2, 0.0, seed=42)
    assert np.array_equal(with_val.test, without_val.test)
    assert without_val.sizes["val"] == 0


def test_splits_are_stratified(bundle):
    splits = make_splits(bundle.labels, 0.2, 0.2, seed=42)
    overall = np.bincount(bundle.labels, minlength=NUM_CLASSES) / len(bundle)
    in_test = np.bincount(bundle.labels[splits.test], minlength=NUM_CLASSES) / len(splits.test)
    assert np.abs(overall - in_test).max() < 0.05


def test_splits_round_trip(tmp_path, bundle):
    splits = make_splits(bundle.labels, 0.2, 0.2, seed=42)
    reloaded = Splits.load(splits.save(tmp_path / "splits.npz"))
    assert np.array_equal(splits.train, reloaded.train)
    assert np.array_equal(splits.test, reloaded.test)


def test_subsample_is_stratified_and_sorted(bundle):
    keep = subsample(bundle.labels, 100, seed=0)
    assert len(keep) == 100
    assert (np.diff(keep) > 0).all()
    assert len(np.unique(bundle.labels[keep])) == NUM_CLASSES


def test_split_summary_lists_every_class(bundle):
    text = split_summary(bundle.labels, make_splits(bundle.labels, 0.2, 0.2, seed=1))
    assert "Cigar-shaped smooth" in text and "TOTAL" in text


def test_class_weights_favour_rare_classes(bundle):
    weights = class_weights(bundle.labels)
    counts = bundle.class_counts()
    assert weights[counts.argmin()] > weights[counts.argmax()]
    assert weights.mean() == pytest.approx(1.0, abs=1e-5)


def test_transform_produces_normalised_tensors(bundle):
    cfg = DataConfig(dataset_id="synthetic", revision=None, image_size=56)
    dataset = GalaxyImageDataset(bundle, np.arange(4), build_transform(cfg))
    image, label = dataset[0]
    assert tuple(image.shape) == (3, 56, 56)
    assert 0 <= label < NUM_CLASSES
    # ImageNet normalisation pushes values well outside [0, 1].
    assert image.min() < 0.0


def test_indexed_dataset_tracks_original_rows(bundle):
    cfg = DataConfig(dataset_id="synthetic", revision=None, image_size=56)
    indices = np.array([7, 3, 11])
    dataset = GalaxyImageDataset(bundle, indices, build_transform(cfg))
    assert len(dataset) == 3
    for position, row in enumerate(indices):
        assert dataset[position][1] == int(bundle.labels[row])


def test_augmentation_only_applies_to_training_transform(bundle):
    cfg = DataConfig(dataset_id="synthetic", revision=None, image_size=56, augment=True)
    eval_dataset = GalaxyImageDataset(bundle, np.arange(2), build_transform(cfg, train=False))
    import torch

    torch.manual_seed(0)
    first = eval_dataset[0][0]
    torch.manual_seed(1)
    assert torch.equal(first, eval_dataset[0][0])


def test_loader_is_reproducible_across_identical_seeds(bundle):
    import torch

    cfg = DataConfig(dataset_id="synthetic", revision=None, image_size=56)
    dataset = GalaxyImageDataset(bundle, np.arange(32), build_transform(cfg))
    batches = []
    for _ in range(2):
        loader = make_loader(dataset, batch_size=8, shuffle=True, seed=5, pin_memory=False)
        batches.append(torch.cat([labels for _, labels in loader]))
    assert torch.equal(batches[0], batches[1])
