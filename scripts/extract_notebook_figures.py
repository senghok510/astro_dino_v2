#!/usr/bin/env python3
"""Pull the figures rendered inside the archived notebooks into docs/figures/.

Three README figures cannot be rebuilt from metrics alone -- the class-example
grid, the confusion matrices and the attention maps all need the images or the
raw predictions. They were rendered during the author's original GPU runs and
saved in the notebook JSON, so this script extracts them rather than leaving
the README without them.

Re-running the pipeline writes equivalent figures into ``runs/<name>/figures/``.

    python scripts/extract_notebook_figures.py
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

from PIL import Image

REPO = Path(__file__).resolve().parents[1]

# (notebook, cell index) -> (destination filename, max width in pixels).
# The two photographic figures are saved as JPEG: they are galaxy cutouts, so
# lossless PNG costs several megabytes for no visible gain. Line-art figures
# (the confusion matrices) stay PNG, where text stays crisp.
WANTED = {
    ("AstroDino_reproduce_V2.ipynb", 6): ("class_examples.jpg", 1500),
    ("AstroDino_reproduce_V2.ipynb", 17): ("probe_confusion_matrices.png", 1800),
    ("AstroDino_reproduce_V2.ipynb", 24): ("attention_galaxy_0.jpg", 950),
}
JPEG_QUALITY = 88


def notebook_images(path: Path):
    """Yield ``(cell_index, png_bytes)`` for every image output in a notebook."""
    notebook = json.loads(path.read_text())
    for index, cell in enumerate(notebook["cells"]):
        for output in cell.get("outputs", []):
            data = output.get("data", {})
            if "image/png" in data:
                payload = data["image/png"]
                if isinstance(payload, list):
                    payload = "".join(payload)
                yield index, base64.b64decode(payload)


def optimise(raw: bytes, destination: Path, max_width: int) -> None:
    """Flatten transparency onto white, downscale and write an optimised image."""
    import io

    image = Image.open(io.BytesIO(raw))
    if image.mode in ("RGBA", "LA", "P"):
        image = image.convert("RGBA")
        canvas = Image.new("RGB", image.size, (255, 255, 255))
        canvas.paste(image, mask=image.split()[-1])
        image = canvas
    else:
        image = image.convert("RGB")

    if image.width > max_width:
        height = round(image.height * max_width / image.width)
        image = image.resize((max_width, height), Image.LANCZOS)

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.suffix.lower() in (".jpg", ".jpeg"):
        image.save(
            destination,
            format="JPEG",
            quality=JPEG_QUALITY,
            optimize=True,
            progressive=True,
        )
    else:
        image.save(destination, format="PNG", optimize=True)
    size_kb = destination.stat().st_size / 1024
    print(f"  {destination.name:32s} {image.width}x{image.height}  {size_kb:6.0f} KB")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebooks-dir", default=str(REPO / "notebooks"))
    parser.add_argument("--figures-dir", default=str(REPO / "docs" / "figures"))
    args = parser.parse_args()

    figures_dir = Path(args.figures_dir)
    written = 0
    for (notebook_name, cell_index), (filename, max_width) in WANTED.items():
        path = Path(args.notebooks_dir) / notebook_name
        if not path.exists():
            print(f"skip: {path} not found")
            continue
        for index, raw in notebook_images(path):
            if index == cell_index:
                print(f"{notebook_name} cell {cell_index}:")
                optimise(raw, figures_dir / filename, max_width)
                written += 1
                break
        else:
            print(f"skip: no image output in {notebook_name} cell {cell_index}")

    print(f"\n{written} figure(s) written to {figures_dir}")
    return 0 if written else 1


if __name__ == "__main__":
    raise SystemExit(main())
