"""``astrodino`` command line interface.

    astrodino explore   --config configs/frozen_vits14.yaml
    astrodino extract   --config configs/frozen_vits14.yaml
    astrodino train     --config configs/lora_vits14.yaml
    astrodino attention --config configs/attention_vits8.yaml
    astrodino embed     --config configs/frozen_vits14.yaml --method tsne
    astrodino report

Any config field can be overridden on the command line with dotted keys, e.g.
``astrodino train --config configs/lora_vits14.yaml --set optim.epochs=5``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import Any

from .config import ADAPTATION_MODES, BACKBONE_EMBEDDING_DIMS, load_config
from .utils import get_logger, setup_logging

LOGGER = get_logger()


def _parse_set(pairs: Sequence[str] | None) -> dict[str, Any]:
    """Turn ``--set a.b=1 --set c=x`` into ``{'a.b': '1', 'c': 'x'}``."""
    overrides: dict[str, Any] = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit(f"--set expects key=value, got {pair!r}")
        key, _, value = pair.partition("=")
        overrides[key.strip()] = value.strip()
    return overrides


def _set_flag(parser: argparse.ArgumentParser, dest: str) -> None:
    parser.add_argument(
        "--set",
        dest=dest,
        action="append",
        metavar="KEY=VALUE",
        help="override any config field, e.g. --set lora.rank=16",
    )


def _common(parser: argparse.ArgumentParser) -> None:
    # Accepted after the subcommand, which is where people type it.
    _set_flag(parser, "set")
    parser.add_argument("--config", type=str, default=None, help="path to a YAML config")
    parser.add_argument("--name", type=str, default=None, help="run name (output subdirectory)")
    parser.add_argument("--seed", type=int, default=None, help="random seed")
    parser.add_argument(
        "--device", type=str, default=None, help="auto | cpu | cuda | cuda:N | mps"
    )
    parser.add_argument("--output-root", type=str, default=None, help="where run directories go")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader workers")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="use a stratified subsample of N images (smoke runs)",
    )
    parser.add_argument(
        "--dataset-id",
        type=str,
        default=None,
        help="Hub dataset id, or 'synthetic' to run offline with generated images",
    )
    parser.add_argument("--amp", action="store_true", help="enable fp16 autocast on CUDA")
    parser.add_argument("--log-level", type=str, default="INFO")


def _model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--backbone", type=str, default=None, choices=sorted(BACKBONE_EMBEDDING_DIMS)
    )
    parser.add_argument("--mode", type=str, default=None, choices=list(ADAPTATION_MODES))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--head-lr", type=float, default=None)
    parser.add_argument("--backbone-lr", type=float, default=None)
    parser.add_argument(
        "--class-weights",
        type=str,
        default=None,
        choices=["balanced", "none"],
        help="re-weight the loss by inverse class frequency",
    )
    parser.add_argument("--augment", action="store_true", help="flips and 90-degree rotations")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="astrodino",
        description="Reproduce the AstroDINO experiments on Galaxy Zoo 10 / DESI Legacy Survey.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    # Also accepted before the subcommand, for `astrodino --set x=1 train`.
    _set_flag(parser, "set_global")
    subparsers = parser.add_subparsers(dest="command", required=True)

    explore = subparsers.add_parser("explore", help="dataset stats and example figures")
    _common(explore)

    extract = subparsers.add_parser("extract", help="cache frozen DINOv2 embeddings")
    _common(extract)
    _model_args(extract)
    extract.add_argument("--force", action="store_true", help="ignore an existing cache")

    train = subparsers.add_parser("train", help="train a classifier and evaluate on test")
    _common(train)
    _model_args(train)

    attention = subparsers.add_parser(
        "attention", help="DINO ViT-S/8 attention maps and segmentation masks"
    )
    _common(attention)
    attention.add_argument(
        "--indices", type=int, nargs="+", default=None, help="dataset rows to visualise"
    )
    attention.add_argument(
        "--cutoff",
        type=float,
        default=None,
        help="cumulative attention-mass cutoff (paper uses 0.60)",
    )

    embed = subparsers.add_parser("embed", help="2D embedding projection and k-NN probe")
    _common(embed)
    _model_args(embed)
    embed.add_argument("--method", type=str, default="tsne", choices=["tsne", "pca"])
    embed.add_argument("--max-points", type=int, default=4000)

    report = subparsers.add_parser("report", help="aggregate finished runs into a table")
    report.add_argument("--output-root", type=str, default="runs")
    report.add_argument("--figures-dir", type=str, default="results/figures")
    report.add_argument("--results-path", type=str, default="results/summary.json")
    report.add_argument("--log-level", type=str, default="INFO")
    _set_flag(report, "set")

    return parser


def _overrides_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """Map the convenience flags onto dotted config keys."""
    mapping = {
        "name": "name",
        "seed": "seed",
        "device": "device",
        "output_root": "output_root",
        "num_workers": "num_workers",
        "limit": "data.limit",
        "dataset_id": "data.dataset_id",
        "backbone": "model.backbone",
        "mode": "model.mode",
        "epochs": "optim.epochs",
        "batch_size": "optim.batch_size",
        "head_lr": "optim.head_lr",
        "backbone_lr": "optim.backbone_lr",
        "cutoff": "attention.cumulative_cutoff",
    }
    overrides: dict[str, Any] = {}
    for attr, dotted in mapping.items():
        value = getattr(args, attr, None)
        if value is not None:
            overrides[dotted] = value

    if getattr(args, "amp", False):
        overrides["amp"] = True
    if getattr(args, "augment", False):
        overrides["data.augment"] = True
    weights = getattr(args, "class_weights", None)
    if weights is not None:
        overrides["optim.class_weights"] = None if weights == "none" else weights
    indices = getattr(args, "indices", None)
    if indices:
        overrides["attention.image_indices"] = tuple(indices)

    # A synthetic dataset has no Hub revision to pin.
    if overrides.get("data.dataset_id") == "synthetic":
        overrides["data.revision"] = None
    return overrides


def main(argv: Sequence[str] | None = None) -> int:
    from . import pipeline

    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(getattr(args, "log_level", "INFO"))

    if args.command == "report":
        pipeline.run_report(
            output_root=args.output_root,
            figures_dir=args.figures_dir,
            results_path=args.results_path,
        )
        return 0

    overrides = {
        **_overrides_from_args(args),
        **_parse_set(getattr(args, "set_global", None)),
        **_parse_set(getattr(args, "set", None)),
    }
    cfg = load_config(args.config, overrides)

    # Give unnamed runs a name that says what they were, so runs/ stays readable.
    if args.config is None and getattr(args, "name", None) is None:
        cfg.name = f"{args.command}_{cfg.model.backbone}_{cfg.model.mode}"

    LOGGER.info("Command: %s | config: %s", args.command, args.config or "(defaults)")

    if args.command == "explore":
        pipeline.run_explore(cfg)
    elif args.command == "extract":
        pipeline.run_extract(cfg, force=args.force)
    elif args.command == "train":
        pipeline.run_train(cfg)
    elif args.command == "attention":
        pipeline.run_attention(cfg)
    elif args.command == "embed":
        pipeline.run_embed(cfg, method=args.method, max_points=args.max_points)
    else:  # pragma: no cover - argparse enforces the choices
        parser.error(f"unknown command {args.command!r}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
