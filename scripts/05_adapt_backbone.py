#!/usr/bin/env python3
"""Adapt the backbone instead of scaling it: last-block and LoRA fine-tuning.

From notebook cells 27-44, which trained a frozen baseline, a last-block
unfreeze and a LoRA variant. Running this script trains all three against one
shared test split so the comparison table is apples to apples.

    python scripts/05_adapt_backbone.py                 # all three
    python scripts/05_adapt_backbone.py --only lora
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401

from astrodino.cli import main

CONFIGS = {
    "frozen": "configs/frozen_vits14.yaml",
    "lastblock": "configs/lastblock_vits14.yaml",
    "lora": "configs/lora_vits14.yaml",
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=sorted(CONFIGS), default=None)
    args, passthrough = parser.parse_known_args()

    names = [args.only] if args.only else ["frozen", "lastblock", "lora"]
    for name in names:
        print(f"\n{'=' * 70}\n{name}\n{'=' * 70}")
        code = main(["train", "--config", CONFIGS[name], *passthrough])
        if code != 0:
            raise SystemExit(code)
    raise SystemExit(main(["report"]))
