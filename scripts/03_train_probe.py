#!/usr/bin/env python3
"""Paper section 5.2: MLP probe on frozen DINOv2 embeddings.

From notebook cells 12-18. Unlike the notebook, the reported checkpoint is
selected on a validation split and the test split is evaluated exactly once.

    python scripts/03_train_probe.py
    python scripts/03_train_probe.py --backbone dinov2_vitl14 --name frozen_vitl14
    python scripts/03_train_probe.py --epochs 5 --limit 2000   # fast check
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

from astrodino.cli import main

if __name__ == "__main__":
    import sys

    raise SystemExit(main(["train", "--config", "configs/frozen_vits14.yaml", *sys.argv[1:]]))
