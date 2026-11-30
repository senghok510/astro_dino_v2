#!/usr/bin/env python3
"""Cache frozen DINOv2 embeddings for the whole dataset.

From notebook cells 10-11. The cache is keyed by a fingerprint of the dataset
revision, backbone and preprocessing, so later stages reuse it only when those
genuinely match.

    python scripts/02_extract_features.py
    python scripts/02_extract_features.py --backbone dinov2_vitl14
    python scripts/02_extract_features.py --force            # ignore the cache
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

from astrodino.cli import main

if __name__ == "__main__":
    import sys

    raise SystemExit(main(["extract", "--config", "configs/frozen_vits14.yaml", *sys.argv[1:]]))
