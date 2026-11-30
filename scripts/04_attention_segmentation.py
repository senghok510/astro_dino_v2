#!/usr/bin/env python3
"""Paper section 5.1: DINO ViT-S/8 attention as unsupervised segmentation.

From notebook cells 20-24. Keeps the patches holding the top ~40% of attention
mass (the paper's "0.6 threshold" on the cumulative distribution) and also
saves a multi-head consensus mask.

    python scripts/04_attention_segmentation.py
    python scripts/04_attention_segmentation.py --indices 0 7 42 --cutoff 0.7
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

from astrodino.cli import main

if __name__ == "__main__":
    import sys

    raise SystemExit(main(["attention", "--config", "configs/attention_vits8.yaml", *sys.argv[1:]]))
