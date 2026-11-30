"""Training and evaluation loops shared by every adaptation mode.

The important discipline here, and the main departure from the notebooks' first
experiment: the checkpoint that gets reported is chosen on a *validation* split,
and the test split is touched exactly once, at the end. The notebook's frozen
probe reported its final-epoch test accuracy with no validation set at all.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .config import OptimConfig
from .metrics import classification_metrics
from .utils import get_logger, write_json

LOGGER = get_logger()


@dataclass
class EpochRecord:
    epoch: int
    train_loss: float
    train_accuracy: float
    val_loss: float | None = None
    val_accuracy: float | None = None
    val_macro_f1: float | None = None
    seconds: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "train_loss": self.train_loss,
            "train_accuracy": self.train_accuracy,
            "val_loss": self.val_loss,
            "val_accuracy": self.val_accuracy,
            "val_macro_f1": self.val_macro_f1,
            "seconds": round(self.seconds, 2),
        }


@dataclass
class FitResult:
    history: list[EpochRecord] = field(default_factory=list)
    best_epoch: int | None = None
    best_score: float | None = None
    select_metric: str = "macro_f1"

    def history_dicts(self) -> list[dict[str, Any]]:
        return [record.as_dict() for record in self.history]

    def curve(self, key: str) -> list[float | None]:
        return [getattr(record, key) for record in self.history]


def build_criterion(optim_cfg: OptimConfig, weights: np.ndarray | None, device) -> nn.Module:
    weight_tensor = None
    if optim_cfg.class_weights == "balanced":
        if weights is None:
            raise ValueError("class_weights='balanced' needs a weight vector")
        weight_tensor = torch.as_tensor(weights, dtype=torch.float32, device=device)
        LOGGER.info("Using balanced class weights: %s", np.round(weights, 3).tolist())
    return nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=optim_cfg.label_smoothing)


def train_one_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device,
    scaler=None,
    progress: bool = True,
    desc: str = "train",
) -> tuple[float, float]:
    """One pass over the training loader; returns ``(mean_loss, accuracy)``."""
    from tqdm.auto import tqdm

    model.train()
    device = torch.device(str(device))
    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    iterator = tqdm(loader, desc=desc, leave=False, unit="batch") if progress else loader
    for inputs, targets in iterator:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.autocast(device_type=device.type, dtype=torch.float16):
                logits = model(inputs)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

        batch = targets.size(0)
        total_loss += loss.item() * batch
        total_correct += int((logits.argmax(dim=1) == targets).sum().item())
        total_examples += batch

    if total_examples == 0:
        raise RuntimeError("the training loader yielded no batches")
    return total_loss / total_examples, total_correct / total_examples


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    device,
    criterion: nn.Module | None = None,
    progress: bool = False,
    desc: str = "eval",
) -> dict[str, Any]:
    """Evaluate on a loader and return metrics plus raw predictions."""
    from tqdm.auto import tqdm

    model.eval()
    device = torch.device(str(device))
    criterion = criterion or nn.CrossEntropyLoss()

    total_loss = 0.0
    total = 0
    targets_all: list[np.ndarray] = []
    preds_all: list[np.ndarray] = []
    probs_all: list[np.ndarray] = []

    iterator = tqdm(loader, desc=desc, leave=False, unit="batch") if progress else loader
    for inputs, targets in iterator:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(inputs)
        total_loss += criterion(logits, targets).item() * targets.size(0)
        total += targets.size(0)
        targets_all.append(targets.cpu().numpy())
        preds_all.append(logits.argmax(dim=1).cpu().numpy())
        probs_all.append(torch.softmax(logits.float(), dim=1).cpu().numpy())

    if total == 0:
        raise RuntimeError("the evaluation loader yielded no batches")

    y_true = np.concatenate(targets_all)
    y_pred = np.concatenate(preds_all)
    metrics = classification_metrics(y_true, y_pred)
    metrics["loss"] = total_loss / total
    metrics["targets"] = y_true
    metrics["predictions"] = y_pred
    metrics["probabilities"] = np.concatenate(probs_all)
    return metrics


def _score(metrics: dict[str, Any], select_metric: str) -> float:
    """Higher is better, so loss is negated."""
    if select_metric == "loss":
        return -metrics["loss"]
    return metrics[select_metric]


def fit(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    train_loader,
    val_loader,
    criterion: nn.Module,
    device,
    optim_cfg: OptimConfig,
    name: str = "run",
    run_dir: str | Path | None = None,
    amp: bool = False,
    progress: bool = True,
    on_epoch: Callable[[EpochRecord], None] | None = None,
) -> FitResult:
    """Train for ``optim_cfg.epochs``, keeping the best checkpoint by validation.

    Only trainable tensors are checkpointed, so a LoRA or last-block run saves
    kilobytes rather than a copy of the whole backbone. History is flushed to
    disk every epoch so a killed run still leaves usable curves.
    """
    import time

    device = torch.device(str(device))
    run_dir = Path(run_dir) if run_dir is not None else None
    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)

    scaler = torch.amp.GradScaler(device.type) if (amp and device.type == "cuda") else None
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    if not trainable_names:
        raise RuntimeError("the model has no trainable parameters")

    result = FitResult(select_metric=optim_cfg.select_metric)
    best_score = -np.inf
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0

    for epoch in range(1, optim_cfg.epochs + 1):
        started = time.time()
        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            scaler=scaler,
            progress=progress,
            desc=f"{name} epoch {epoch}/{optim_cfg.epochs}",
        )

        record = EpochRecord(
            epoch=epoch,
            train_loss=train_loss,
            train_accuracy=train_accuracy,
            seconds=time.time() - started,
        )

        improved = False
        if val_loader is not None:
            validation = evaluate(model, val_loader, device, criterion=criterion)
            record.val_loss = validation["loss"]
            record.val_accuracy = validation["accuracy"]
            record.val_macro_f1 = validation["macro_f1"]
            score = _score(validation, optim_cfg.select_metric)
            improved = score > best_score
        else:
            # With no validation split, fall back to the last epoch.
            score = float(epoch)
            improved = True

        if improved:
            best_score = score
            result.best_epoch = epoch
            result.best_score = score
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
                if key in trainable_names
            }
            if run_dir is not None:
                torch.save(
                    {
                        "trainable_state_dict": best_state,
                        "epoch": epoch,
                        "select_metric": optim_cfg.select_metric,
                        "score": float(score),
                    },
                    run_dir / f"{name}_best.pt",
                )
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        result.history.append(record)
        LOGGER.info(
            "%s | epoch %02d/%d | train loss %.4f acc %.4f%s%s",
            name,
            epoch,
            optim_cfg.epochs,
            train_loss,
            train_accuracy,
            ""
            if record.val_accuracy is None
            else f" | val acc {record.val_accuracy:.4f} F1 {record.val_macro_f1:.4f}",
            " *" if improved and val_loader is not None else "",
        )

        if run_dir is not None:
            write_json(run_dir / f"{name}_history.json", result.history_dicts())
        if on_epoch is not None:
            on_epoch(record)

        patience = optim_cfg.early_stopping_patience
        if patience is not None and epochs_without_improvement >= patience:
            LOGGER.info("%s | early stop after %d epochs without improvement", name, patience)
            break

    if best_state is not None:
        missing, unexpected = model.load_state_dict(best_state, strict=False)
        if unexpected:
            raise RuntimeError(f"unexpected keys when restoring best checkpoint: {unexpected[:5]}")
        LOGGER.info(
            "%s | restored epoch %s (val %s %.4f)",
            name,
            result.best_epoch,
            optim_cfg.select_metric,
            result.best_score if result.best_score is not None else float("nan"),
        )
    return result
