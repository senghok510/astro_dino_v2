"""Seeding, device selection, environment capture and small JSON helpers."""

from __future__ import annotations

import json
import logging
import os
import platform
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

LOGGER_NAME = "astrodino"


def get_logger(name: str = LOGGER_NAME) -> logging.Logger:
    return logging.getLogger(name)


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure one stream handler for the package logger."""
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level.upper())
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
        )
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and torch, and optionally pin cuDNN to determinism.

    The notebooks seeded the three RNGs but left DataLoader worker processes
    unseeded, so any run with ``num_workers > 0`` drifted. ``seed_worker``
    below closes that gap.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = not bool(deterministic)


def seed_worker(worker_id: int) -> None:
    """DataLoader ``worker_init_fn`` that derives each worker's seed from torch."""
    import torch

    worker_seed = (torch.initial_seed() + worker_id) % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def resolve_device(requested: str = "auto") -> object:
    """Return a torch device, falling back from CUDA to MPS to CPU.

    The notebooks hard-failed without CUDA (``raise RuntimeError``), which made
    every cell unusable on a laptop. Feature extraction and the probe are
    perfectly workable on CPU for a smoke run.
    """
    import torch

    if requested not in ("auto", "cpu", "cuda", "mps") and not requested.startswith("cuda:"):
        raise ValueError(f"unknown device {requested!r}")
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe_device(device: object) -> str:
    import torch

    device = torch.device(str(device))
    if device.type == "cuda" and torch.cuda.is_available():
        return torch.cuda.get_device_name(device.index or 0)
    return device.type


def environment_snapshot() -> dict[str, Any]:
    """Record library versions and hardware so a results file is self-describing."""
    snapshot: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
    }
    try:
        import torch

        snapshot["torch"] = torch.__version__
        snapshot["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            snapshot["gpu"] = torch.cuda.get_device_name(0)
            snapshot["cuda"] = torch.version.cuda
    except ImportError:  # pragma: no cover - torch is a hard runtime dep
        snapshot["torch"] = None
    try:
        import sklearn

        snapshot["scikit_learn"] = sklearn.__version__
    except ImportError:  # pragma: no cover
        pass
    snapshot["git_commit"] = _git_commit()
    return snapshot


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            cwd=Path(__file__).resolve().parent,
        )
    except (OSError, subprocess.SubprocessError):  # pragma: no cover
        return None
    return out.stdout.strip() or None


def write_json(path: str | Path, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n")
    return path


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def count_parameters(module: object) -> tuple[int, int]:
    """Return ``(trainable, total)`` parameter counts for a torch module."""
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return trainable, total


def format_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    """Render a fixed-width text table, used for every console summary."""
    if not rows:
        return "(no rows)"
    widths = {
        c: max(len(c), *(len(_cell(r.get(c))) for r in rows)) for c in columns
    }
    header = "  ".join(c.ljust(widths[c]) for c in columns)
    rule = "  ".join("-" * widths[c] for c in columns)
    body = [
        "  ".join(_cell(r.get(c)).ljust(widths[c]) for c in columns) for r in rows
    ]
    return "\n".join([header, rule, *body])


def _cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)
