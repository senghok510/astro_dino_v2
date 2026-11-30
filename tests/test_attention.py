"""The cumulative attention-mass masking from paper section 5.1."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from astrodino.attention import (
    consensus_mask,
    cumulative_mass_mask,
    extract_attention,
)
from astrodino.config import AttentionConfig, DataConfig
from astrodino.data import load_galaxies


def test_retained_mass_tracks_one_minus_the_cutoff():
    """The paper's "0.6 threshold" must keep ~40% of the attention mass."""
    torch.manual_seed(0)
    attention = torch.rand(6, 784) + 0.01
    _masks, retained = cumulative_mass_mask(attention, 0.60)
    assert np.allclose(retained.numpy(), 0.40, atol=0.02)


@pytest.mark.parametrize("cutoff", [0.2, 0.5, 0.6, 0.8, 0.95])
def test_retained_mass_for_several_cutoffs(cutoff):
    torch.manual_seed(1)
    attention = torch.rand(4, 784) + 0.01
    _masks, retained = cumulative_mass_mask(attention, cutoff)
    assert np.allclose(retained.numpy(), 1.0 - cutoff, atol=0.03)


def test_a_higher_cutoff_keeps_fewer_patches():
    torch.manual_seed(0)
    attention = torch.rand(3, 784) + 0.01
    loose, _ = cumulative_mass_mask(attention, 0.3)
    tight, _ = cumulative_mass_mask(attention, 0.8)
    assert tight.sum().item() < loose.sum().item()


def test_the_mask_selects_the_highest_attention_patches():
    attention = torch.arange(1, 101, dtype=torch.float32).unsqueeze(0)
    masks, _ = cumulative_mass_mask(attention, 0.60)
    selected = attention[0][masks[0]]
    rejected = attention[0][~masks[0]]
    assert selected.min() > rejected.max()


def test_mask_is_not_a_raw_value_threshold():
    """Thresholding raw values at 0.6 would select nothing; this must not."""
    attention = torch.full((1, 784), 1.0 / 784)
    masks, _ = cumulative_mass_mask(attention, 0.60)
    assert 0 < masks.sum().item() < 784
    assert (attention < 0.6).all()


@pytest.mark.parametrize("cutoff", [0.0, 1.0, -0.1, 1.5])
def test_invalid_cutoffs_are_rejected(cutoff):
    with pytest.raises(ValueError, match="cumulative_cutoff"):
        cumulative_mass_mask(torch.rand(2, 16), cutoff)


def test_wrong_shape_is_rejected():
    with pytest.raises(ValueError, match="heads, patches"):
        cumulative_mass_mask(torch.rand(2, 4, 16), 0.6)


def test_extract_attention_shapes(stub_dino_vits8):
    from astrodino.backbones import load_dino_vits8

    cfg = AttentionConfig(input_size=56, patch_size=8)
    data_cfg = DataConfig(dataset_id="synthetic", revision=None, limit=60)
    bundle = load_galaxies(data_cfg)
    result = extract_attention(
        load_dino_vits8(device="cpu"), bundle.image(0), cfg, data_cfg, "cpu", index=0
    )
    assert result.grid_shape == (7, 7)
    assert result.attention_maps.shape == (6, 56, 56)
    assert result.masks.shape == (6, 56, 56)
    assert result.masks.dtype == bool
    assert result.patch_attention.shape == (6, 49)
    assert result.index == 0


def test_attention_result_round_trips_to_npz(tmp_path, stub_dino_vits8):
    from astrodino.backbones import load_dino_vits8

    cfg = AttentionConfig(input_size=56, patch_size=8)
    data_cfg = DataConfig(dataset_id="synthetic", revision=None, limit=60)
    bundle = load_galaxies(data_cfg)
    result = extract_attention(
        load_dino_vits8(device="cpu"), bundle.image(1), cfg, data_cfg, "cpu", index=1
    )
    path = result.save(tmp_path / "attention.npz")
    with np.load(path) as handle:
        assert np.array_equal(handle["masks"], result.masks)
        assert handle["retained_mass"].shape == (6,)
    summary = result.summary()
    assert summary["n_heads"] == 6 and len(summary["retained_attention_mass"]) == 6


def test_consensus_mask_is_stricter_than_any_single_head(stub_dino_vits8):
    from astrodino.backbones import load_dino_vits8

    cfg = AttentionConfig(input_size=56, patch_size=8)
    data_cfg = DataConfig(dataset_id="synthetic", revision=None, limit=60)
    bundle = load_galaxies(data_cfg)
    result = extract_attention(
        load_dino_vits8(device="cpu"), bundle.image(0), cfg, data_cfg, "cpu"
    )
    union = result.masks.any(axis=0)
    strict = consensus_mask(result, min_heads=result.n_heads)
    assert strict.sum() <= union.sum()
    assert consensus_mask(result, min_heads=1).sum() == union.sum()
    with pytest.raises(ValueError, match="min_heads"):
        consensus_mask(result, min_heads=result.n_heads + 1)
