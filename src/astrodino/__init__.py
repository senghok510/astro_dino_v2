"""AstroDINO: reproducing DINO/DINOv2 experiments on DESI Legacy Survey galaxies.

A runnable, scripted reproduction of "AstroDINO: Self-Supervised Learning on
Astronomical Images" (Manwadkar & Kapare), originally written as Colab
notebooks and refactored here into a seeded, configurable pipeline.
"""

__version__ = "0.2.0"

CLASS_NAMES = (
    "Disturbed",
    "Merging",
    "Round smooth",
    "Intermediate smooth",
    "Cigar-shaped smooth",
    "Barred spiral",
    "Unbarred tight spiral",
    "Unbarred loose spiral",
    "Edge-on without bulge",
    "Edge-on with bulge",
)

NUM_CLASSES = len(CLASS_NAMES)

__all__ = ["CLASS_NAMES", "NUM_CLASSES", "__version__"]
