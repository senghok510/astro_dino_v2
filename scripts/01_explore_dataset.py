#!/usr/bin/env python3
"""Dataset overview: class counts, the stratified splits and example cutouts.

From notebook cells 4-9: loads GZ10, prints the class distribution, draws the
80/20(/20) splits and saves the class-example figure (paper figure 5).

    python scripts/01_explore_dataset.py
    python scripts/01_explore_dataset.py --limit 500        # quick look
"""

from __future__ import annotations

import _bootstrap  # noqa: F401  (path setup)

from astrodino.cli import main

if __name__ == "__main__":
    import sys

    raise SystemExit(main(["explore", "--config", "configs/frozen_vits14.yaml", *sys.argv[1:]]))
