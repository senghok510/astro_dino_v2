#!/usr/bin/env python3
"""Parse the archived notebooks' outputs into a machine-readable results file.

The notebooks in ``notebooks/`` carry the outputs of the author's original GPU
runs. The numbers quoted in the README come from those runs, so rather than
transcribing them by hand this script parses them out of the notebook JSON into
``results/recorded_metrics.json``, which the figure script then plots.

    python scripts/extract_notebook_results.py

Re-run it after re-executing a notebook; it is pure parsing, with no training.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401

from astrodino import CLASS_NAMES

REPO = Path(__file__).resolve().parents[1]

EPOCH_PROBE = re.compile(
    r"Epoch (\d+)/\d+ \| Train loss: ([\d.]+) \| Train accuracy: ([\d.]+)"
)
EPOCH_ADAPT = re.compile(
    r"(\w+) \| epoch (\d+) \| train loss ([\d.]+) \| "
    r"val accuracy ([\d.]+) \| val F1 ([\d.]+)"
)
TEST_LINE = re.compile(r"Test accuracy: ([\d.]+).*?\n?.*?Test macro-F1: ([\d.]+)", re.S)
COMPARISON = re.compile(r"(Frozen DINOv2 \+ MLP|Last block \+ MLP)\s+([\d.]+)\s+([\d.]+)")
LORA_TEST = re.compile(r"LoRA test accuracy: ([\d.]+)\s*\nLoRA test macro-F1: ([\d.]+)")
SELECTED = re.compile(r"(\w+): selected epoch (\d+), val F1 ([\d.]+)")
CLASS_COUNT = re.compile(r"^\s*(\d):\s+(.+?)\s{2,}(\d+)\s*$", re.M)
GPU = re.compile(r"GPU: (.+)")
TORCH = re.compile(r"PyTorch: (.+)")


def cell_text(notebook: dict[str, Any]) -> list[str]:
    """Flatten each cell's stream and result outputs into one string per cell."""
    texts = []
    for cell in notebook["cells"]:
        parts: list[str] = []
        for output in cell.get("outputs", []):
            if output.get("output_type") == "stream":
                parts.append("".join(output.get("text", [])))
            elif output.get("output_type") == "execute_result":
                parts.append("".join(output.get("data", {}).get("text/plain", [])))
        texts.append("".join(parts))
    return texts


def parse_classification_report(text: str) -> list[dict[str, Any]] | None:
    """Pull per-class precision/recall/F1/support out of a sklearn report."""
    rows = []
    for class_id, name in enumerate(CLASS_NAMES):
        pattern = re.compile(
            re.escape(name) + r"\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)"
        )
        match = pattern.search(text)
        if match is None:
            return None
        rows.append(
            {
                "id": class_id,
                "class": name,
                "precision": float(match.group(1)),
                "recall": float(match.group(2)),
                "f1": float(match.group(3)),
                "support": int(match.group(4)),
            }
        )
    return rows


def parse_notebook(path: Path) -> dict[str, Any]:
    notebook = json.loads(path.read_text())
    texts = cell_text(notebook)
    blob = "\n".join(texts)

    # Dataset class counts, printed when the notebook loads GZ10.
    counts: dict[str, int] = {}
    for _class_id, name, count in CLASS_COUNT.findall(blob):
        if name.strip() in CLASS_NAMES:
            counts[name.strip()] = int(count)

    result: dict[str, Any] = {
        "notebook": path.name,
        "class_counts": (
            [counts[name] for name in CLASS_NAMES] if len(counts) == len(CLASS_NAMES) else None
        ),
        "gpu": (GPU.search(blob).group(1).strip() if GPU.search(blob) else None),
        "torch": (TORCH.search(blob).group(1).strip() if TORCH.search(blob) else None),
        "histories": {},
        "runs": {},
        "selected_epochs": {},
    }

    # Frozen probe (paper section 5.2): train-only history, no validation split.
    probe_history = []
    for text in texts:
        matches = EPOCH_PROBE.findall(text)
        if len(matches) > 5:
            probe_history = [
                {"epoch": int(e), "train_loss": float(loss), "train_accuracy": float(acc)}
                for e, loss, acc in matches
            ]
            break
    if probe_history:
        result["histories"]["probe_no_val"] = probe_history

    # Adaptation experiments: per-epoch validation metrics per run name.
    for text in texts:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for name, epoch, loss, accuracy, f1 in EPOCH_ADAPT.findall(text):
            grouped.setdefault(name, []).append(
                {
                    "epoch": int(epoch),
                    "train_loss": float(loss),
                    "val_accuracy": float(accuracy),
                    "val_macro_f1": float(f1),
                }
            )
        for name, history in grouped.items():
            if len(history) > len(result["histories"].get(name, [])):
                result["histories"][name] = history

    for name, epoch, f1 in SELECTED.findall(blob):
        result["selected_epochs"][name] = {"epoch": int(epoch), "val_macro_f1": float(f1)}

    # Test metrics.
    for text in texts:
        test = TEST_LINE.search(text)
        if test and "Test accuracy" in text:
            result["runs"]["probe_no_val"] = {
                "accuracy": float(test.group(1)),
                "macro_f1": float(test.group(2)),
                "per_class": parse_classification_report(text),
            }
            break

    for text in texts:
        for method, accuracy, f1 in COMPARISON.findall(text):
            key = "frozen" if method.startswith("Frozen") else "lastblock"
            result["runs"][key] = {"accuracy": float(accuracy), "macro_f1": float(f1)}

    for text in texts:
        lora = LORA_TEST.search(text)
        if lora:
            result["runs"]["lora"] = {
                "accuracy": float(lora.group(1)),
                "macro_f1": float(lora.group(2)),
                "per_class": parse_classification_report(text),
            }
            break

    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--notebooks",
        nargs="+",
        default=[str(REPO / "notebooks" / "AstroDino_reproduce_V2.ipynb"),
                 str(REPO / "notebooks" / "AstroDino_reproduce.ipynb")],
    )
    parser.add_argument("--out", default=str(REPO / "results" / "recorded_metrics.json"))
    args = parser.parse_args()

    parsed = [parse_notebook(Path(p)) for p in args.notebooks]
    primary = parsed[0]

    payload = {
        "provenance": {
            "source": "parsed from the committed notebooks' saved outputs",
            "notebooks": [p["notebook"] for p in parsed],
            "primary": primary["notebook"],
            "gpu": primary["gpu"],
            "torch": primary["torch"],
            "note": (
                "These are the author's original Colab runs, not a re-run in CI. "
                "Regenerate with scripts/extract_notebook_results.py after re-executing "
                "a notebook, or run the CLI to produce runs/*/metrics.json instead."
            ),
        },
        "notebooks": parsed,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")

    print(f"Wrote {out}")
    for entry in parsed:
        print(f"\n{entry['notebook']} (GPU: {entry['gpu']})")
        for name, run in entry["runs"].items():
            per_class = "with per-class" if run.get("per_class") else "no per-class"
            print(
                f"  {name:14s} accuracy {run['accuracy']:.4f}  "
                f"macro-F1 {run['macro_f1']:.4f}  ({per_class})"
            )
        for name, history in entry["histories"].items():
            print(f"  history {name:14s} {len(history)} epochs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
