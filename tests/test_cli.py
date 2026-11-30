"""Argument parsing, flag-to-config mapping and the CLI entry point."""

from __future__ import annotations

import pytest
import yaml

from astrodino.cli import _overrides_from_args, _parse_set, build_parser, main
from astrodino.config import load_config


def _overrides(argv):
    args = build_parser().parse_args(argv)
    return {
        **_overrides_from_args(args),
        **_parse_set(getattr(args, "set_global", None)),
        **_parse_set(getattr(args, "set", None)),
    }


def test_every_stage_is_reachable():
    parser = build_parser()
    for command in ("explore", "extract", "train", "attention", "embed", "report"):
        assert parser.parse_args([command]).command == command


def test_a_command_is_required():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_flags_map_onto_dotted_config_keys():
    overrides = _overrides(
        ["train", "--backbone", "dinov2_vitl14", "--mode", "lastblock", "--epochs", "5",
         "--batch-size", "16", "--limit", "500", "--seed", "7", "--device", "cpu"]
    )
    assert overrides == {
        "model.backbone": "dinov2_vitl14",
        "model.mode": "lastblock",
        "optim.epochs": 5,
        "optim.batch_size": 16,
        "data.limit": 500,
        "seed": 7,
        "device": "cpu",
    }


def test_set_overrides_reach_the_config(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({"optim": {"epochs": 30}}))
    overrides = _overrides(["train", "--set", "lora.rank=32", "--set", "optim.epochs=2"])
    cfg = load_config(path, overrides)
    assert cfg.lora.rank == 32 and cfg.optim.epochs == 2


def test_set_works_before_and_after_the_subcommand():
    assert _overrides(["train", "--set", "lora.rank=4"])["lora.rank"] == "4"
    assert _overrides(["--set", "lora.rank=4", "train"])["lora.rank"] == "4"


def test_set_requires_key_equals_value():
    with pytest.raises(SystemExit, match="key=value"):
        _parse_set(["lora.rank"])


def test_synthetic_dataset_clears_the_pinned_revision():
    overrides = _overrides(["train", "--dataset-id", "synthetic"])
    assert overrides["data.revision"] is None
    assert load_config(None, overrides).data.revision is None


def test_class_weights_none_is_passed_through_as_null():
    assert _overrides(["train", "--class-weights", "none"])["optim.class_weights"] is None
    assert _overrides(["train", "--class-weights", "balanced"])["optim.class_weights"] == "balanced"


def test_boolean_flags_default_off():
    assert "amp" not in _overrides(["train"])
    assert _overrides(["train", "--amp"])["amp"] is True
    assert _overrides(["train", "--augment"])["data.augment"] is True


def test_attention_indices_and_cutoff():
    overrides = _overrides(["attention", "--indices", "3", "9", "--cutoff", "0.8"])
    assert overrides["attention.image_indices"] == (3, 9)
    cfg = load_config(None, overrides)
    assert cfg.attention.cumulative_cutoff == pytest.approx(0.8)


def test_unknown_backbone_is_rejected_by_argparse():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["train", "--backbone", "resnet50"])


def test_main_runs_a_stage_end_to_end(tmp_path, stub_backbone):
    exit_code = main(
        [
            "train",
            "--dataset-id", "synthetic",
            "--limit", "120",
            "--device", "cpu",
            "--epochs", "1",
            "--batch-size", "16",
            "--name", "cli_smoke",
            "--output-root", str(tmp_path / "runs"),
            "--num-workers", "0",
            "--set", f"feature_cache_dir={tmp_path / 'cache'}",
            "--set", "data.image_size=56",
            "--set", "model.hidden_dim=32",
        ]
    )
    assert exit_code == 0
    assert (tmp_path / "runs" / "cli_smoke" / "metrics.json").exists()


def test_unnamed_runs_get_a_descriptive_name(tmp_path, stub_backbone):
    main(
        [
            "extract",
            "--dataset-id", "synthetic",
            "--limit", "120",
            "--device", "cpu",
            "--mode", "frozen",
            "--output-root", str(tmp_path / "runs"),
            "--num-workers", "0",
            "--set", f"feature_cache_dir={tmp_path / 'cache'}",
            "--set", "data.image_size=56",
        ]
    )
    assert (tmp_path / "runs" / "extract_dinov2_vits14_frozen").is_dir()
