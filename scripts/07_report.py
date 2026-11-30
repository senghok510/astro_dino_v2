#!/usr/bin/env python3
"""Aggregate every finished run into one table and the comparison figures.

Reads ``runs/*/metrics.json`` and writes ``results/summary.json``,
``results/summary.txt`` and the figures used in the README.

    python scripts/07_report.py
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

from astrodino.cli import main

if __name__ == "__main__":
    import sys

    raise SystemExit(main(["report", *sys.argv[1:]]))
