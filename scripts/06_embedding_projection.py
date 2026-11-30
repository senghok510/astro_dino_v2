#!/usr/bin/env python3
"""Paper figure 7: 2D projection of the embeddings, plus a k-NN probe.

The notebooks never produced this figure even though the paper discusses which
classes separate in embedding space. The k-NN accuracy on raw embeddings
measures the class structure present before any classifier is trained.

    python scripts/06_embedding_projection.py
    python scripts/06_embedding_projection.py --method pca
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

from astrodino.cli import main

if __name__ == "__main__":
    import sys

    raise SystemExit(main(["embed", "--config", "configs/frozen_vits14.yaml", *sys.argv[1:]]))
