"""Training loop behaviour: checkpoint selection, determinism, early stopping."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from astrodino import NUM_CLASSES
from astrodino.config import OptimConfig
from astrodino.engine import build_criterion, evaluate, fit, train_one_epoch
from astrodino.metrics import classification_metrics, comparison_table, confusion_matrices
from astrodino.models import MorphologyMLP
from astrodino.utils import set_seed


def _separable_task(n=256, dim=16, seed=0):
    """A linearly separable classification task the head can actually learn."""
    generator = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, NUM_CLASSES, (n,), generator=generator)
    centres = torch.randn(NUM_CLASSES, dim, generator=generator) * 4.0
    features = centres[labels] + torch.randn(n, dim, generator=generator) * 0.4
    return TensorDataset(features, labels)


@pytest.fixture
def loaders():
    train = DataLoader(_separable_task(seed=0), batch_size=32, shuffle=False)
    val = DataLoader(_separable_task(n=96, seed=1), batch_size=32)
    return train, val


def _model(dim=16):
    return MorphologyMLP(dim, hidden_dim=32, num_classes=NUM_CLASSES)


def test_train_one_epoch_reduces_the_loss(loaders):
    set_seed(0)
    train, _ = loaders
    model = _model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    criterion = torch.nn.CrossEntropyLoss()
    first, _ = train_one_epoch(model, train, optimizer, criterion, "cpu", progress=False)
    for _ in range(5):
        last, accuracy = train_one_epoch(
            model, train, optimizer, criterion, "cpu", progress=False
        )
    assert last < first
    assert accuracy > 0.5


def test_evaluate_returns_metrics_and_aligned_predictions(loaders):
    _train, val = loaders
    result = evaluate(_model(), val, "cpu")
    assert 0.0 <= result["accuracy"] <= 1.0
    assert result["targets"].shape == result["predictions"].shape == (96,)
    assert result["probabilities"].shape == (96, NUM_CLASSES)
    assert np.allclose(result["probabilities"].sum(axis=1), 1.0, atol=1e-5)
    assert result["loss"] > 0


def test_fit_selects_the_best_validation_epoch(tmp_path, loaders):
    set_seed(0)
    train, val = loaders
    model = _model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    cfg = OptimConfig(epochs=6, select_metric="macro_f1")
    result = fit(
        model,
        optimizer,
        train,
        val,
        torch.nn.CrossEntropyLoss(),
        "cpu",
        cfg,
        name="unit",
        run_dir=tmp_path,
        progress=False,
    )
    assert len(result.history) == 6
    scores = [r.val_macro_f1 for r in result.history]
    assert result.best_epoch == int(np.argmax(scores)) + 1
    assert result.best_score == pytest.approx(max(scores))
    # History is flushed every epoch and the best checkpoint is on disk.
    assert (tmp_path / "unit_history.json").exists()
    checkpoint = torch.load(tmp_path / "unit_best.pt", weights_only=False)
    assert checkpoint["epoch"] == result.best_epoch


def test_fit_restores_the_selected_checkpoint(tmp_path, loaders):
    """The reported model must be the selected epoch, not the final one."""
    set_seed(0)
    train, val = loaders
    model = _model()
    cfg = OptimConfig(epochs=5)
    result = fit(
        model,
        torch.optim.Adam(model.parameters(), lr=5e-2),
        train,
        val,
        torch.nn.CrossEntropyLoss(),
        "cpu",
        cfg,
        name="unit",
        run_dir=tmp_path,
        progress=False,
    )
    restored = evaluate(model, val, "cpu")["macro_f1"]
    assert restored == pytest.approx(result.best_score, abs=1e-6)


def test_fit_is_reproducible_under_the_same_seed(loaders):
    train, val = loaders
    cfg = OptimConfig(epochs=3)
    histories = []
    for _ in range(2):
        set_seed(123)
        model = _model()
        histories.append(
            fit(
                model,
                torch.optim.Adam(model.parameters(), lr=1e-2),
                train,
                val,
                torch.nn.CrossEntropyLoss(),
                "cpu",
                cfg,
                name="unit",
                progress=False,
            ).curve("train_loss")
        )
    assert histories[0] == pytest.approx(histories[1])


def test_fit_without_validation_falls_back_to_the_last_epoch(loaders):
    set_seed(0)
    train, _ = loaders
    model = _model()
    result = fit(
        model,
        torch.optim.Adam(model.parameters(), lr=1e-2),
        train,
        None,
        torch.nn.CrossEntropyLoss(),
        "cpu",
        OptimConfig(epochs=3),
        name="unit",
        progress=False,
    )
    assert result.best_epoch == 3
    assert all(r.val_accuracy is None for r in result.history)


def test_early_stopping_halts_a_stalled_run(loaders):
    set_seed(0)
    train, val = loaders
    model = _model()
    for parameter in model.parameters():  # a frozen-but-trainable model never improves
        parameter.requires_grad_(True)
    result = fit(
        model,
        torch.optim.Adam(model.parameters(), lr=0.0),  # zero LR: no progress possible
        train,
        val,
        torch.nn.CrossEntropyLoss(),
        "cpu",
        OptimConfig(epochs=20, early_stopping_patience=2),
        name="unit",
        progress=False,
    )
    assert len(result.history) < 20


def test_fit_rejects_a_model_with_no_trainable_parameters(loaders):
    train, val = loaders
    model = _model()
    model.requires_grad_(False)
    with pytest.raises(RuntimeError, match="no trainable parameters"):
        fit(
            model,
            torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))]),
            train,
            val,
            torch.nn.CrossEntropyLoss(),
            "cpu",
            OptimConfig(epochs=1),
            progress=False,
        )


def test_balanced_class_weights_reach_the_criterion():
    weights = np.linspace(0.5, 2.0, NUM_CLASSES).astype(np.float32)
    criterion = build_criterion(OptimConfig(class_weights="balanced"), weights, "cpu")
    assert criterion.weight is not None
    assert torch.allclose(criterion.weight, torch.tensor(weights))
    assert build_criterion(OptimConfig(), None, "cpu").weight is None
    with pytest.raises(ValueError, match="needs a weight vector"):
        build_criterion(OptimConfig(class_weights="balanced"), None, "cpu")


def test_metrics_agree_with_a_perfect_and_a_wrong_prediction():
    y = np.arange(NUM_CLASSES)
    perfect = classification_metrics(y, y)
    assert perfect["accuracy"] == 1.0 and perfect["macro_f1"] == 1.0
    wrong = classification_metrics(y, (y + 1) % NUM_CLASSES)
    assert wrong["accuracy"] == 0.0


def test_confusion_matrices_are_square_and_row_normalised():
    rng = np.random.default_rng(0)
    y = rng.integers(0, NUM_CLASSES, 200)
    p = rng.integers(0, NUM_CLASSES, 200)
    counts, normalized = confusion_matrices(y, p)
    assert counts.shape == (NUM_CLASSES, NUM_CLASSES)
    assert counts.sum() == 200
    assert np.allclose(normalized.sum(axis=1), 1.0)


def test_metrics_reject_mismatched_shapes():
    with pytest.raises(ValueError, match="shape mismatch"):
        classification_metrics(np.zeros(5), np.zeros(6))


def test_comparison_table_renders_runs():
    text = comparison_table(
        [
            {"method": "frozen", "backbone": "dinov2_vits14", "accuracy": 0.669, "macro_f1": 0.640,
             "trainable_params": 101130},
            {"method": "lora", "backbone": "dinov2_vits14", "accuracy": 0.781, "macro_f1": 0.759,
             "trainable_params": 113418},
        ]
    )
    assert "frozen" in text and "lora" in text and "101,130" in text
