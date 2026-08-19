"""Tests for the correlated (bursty) dropout model.

The point of the model is the property the i.i.d. dropout cannot produce: long runs of
consecutive suppressed detections. Every test here is ultimately about that.
"""

from __future__ import annotations

import pytest
import torch

from isaac_so_arm101.teacher_compat.dropout import BurstDropout


def _max_run(mask_seq: torch.Tensor) -> int:
    """Longest run of consecutive True per env, maximised over envs. mask_seq: (T, N)."""
    best = 0
    run = torch.zeros(mask_seq.shape[1], dtype=torch.long)
    for row in mask_seq:
        run = torch.where(row, run + 1, torch.zeros_like(run))
        best = max(best, int(run.max()))
    return best


def _roll(d: BurstDropout, steps: int) -> torch.Tensor:
    d.reset()
    return torch.stack([d.step().clone() for _ in range(steps)])


def test_occlusions_are_long_runs_not_single_steps():
    """The whole reason this model exists (STRATEGY §2.7 caveat 3)."""
    d = BurstDropout(32, "cpu", mean_visible_steps=60, mean_occluded_steps=60, seed=0)
    assert _max_run(_roll(d, 3000)) > 20


def test_iid_dropout_at_the_same_rate_cannot_produce_those_runs():
    """Contrast case: an i.i.d. coin flip at p=0.5 almost never runs 20 steps."""
    g = torch.Generator().manual_seed(0)
    iid = torch.rand(3000, 32, generator=g) < 0.5
    assert _max_run(iid) < 20


def test_occluded_fraction_tracks_the_stationary_prediction():
    d = BurstDropout(64, "cpu", mean_visible_steps=90, mean_occluded_steps=30, seed=1)
    frac = _roll(d, 6000).float().mean().item()
    assert d.stationary_occluded_fraction == pytest.approx(0.25)
    assert frac == pytest.approx(0.25, abs=0.05)


def test_mean_dwell_times_are_approximately_as_requested():
    d = BurstDropout(64, "cpu", mean_visible_steps=50, mean_occluded_steps=50, seed=2)
    seq = _roll(d, 8000)
    transitions = (seq[1:] != seq[:-1]).sum().item()
    # each full cycle is two transitions and lasts ~100 steps
    cycles = transitions / 2
    mean_cycle = seq.shape[0] * seq.shape[1] / max(cycles, 1)
    assert mean_cycle == pytest.approx(100.0, rel=0.25)


def test_starts_visible_after_reset():
    d = BurstDropout(16, "cpu", mean_visible_steps=10, mean_occluded_steps=10, seed=3)
    for _ in range(200):
        d.step()
    d.reset()
    assert not d.occluded.any(), "an episode must start visible so early staleness is geometric"


def test_partial_reset_only_clears_the_given_envs():
    d = BurstDropout(8, "cpu", mean_visible_steps=1.0, mean_occluded_steps=1000.0, seed=4)
    for _ in range(5):
        d.step()
    assert d.occluded.all()
    d.reset(torch.tensor([2, 5]))
    assert not d.occluded[2] and not d.occluded[5]
    assert d.occluded[torch.tensor([0, 1, 3, 4, 6, 7])].all()


def test_does_not_consume_the_global_torch_rng():
    """P0.2 pairs conditions by seed; a model drawing from the shared stream would shift
    every subsequent sim draw and silently destroy that pairing."""
    torch.manual_seed(123)
    reference = torch.rand(5)
    torch.manual_seed(123)
    d = BurstDropout(8, "cpu", mean_visible_steps=10, mean_occluded_steps=10, seed=5)
    for _ in range(50):
        d.step()
    assert torch.equal(torch.rand(5), reference)


def test_reproducible_for_a_given_seed():
    a = _roll(BurstDropout(8, "cpu", mean_visible_steps=20, mean_occluded_steps=20, seed=9), 500)
    b = _roll(BurstDropout(8, "cpu", mean_visible_steps=20, mean_occluded_steps=20, seed=9), 500)
    assert torch.equal(a, b)


@pytest.mark.parametrize("visible, occluded", [(0.0, 10.0), (10.0, 0.0), (-1.0, 10.0)])
def test_rejects_non_positive_dwell_times(visible, occluded):
    with pytest.raises(ValueError):
        BurstDropout(4, "cpu", mean_visible_steps=visible, mean_occluded_steps=occluded)


def test_dwell_of_one_step_degenerates_to_a_fair_coin():
    """Guards the p = min(1, 1/mean) clamp: mean dwell 1 means leave every step."""
    d = BurstDropout(4, "cpu", mean_visible_steps=1.0, mean_occluded_steps=1.0, seed=6)
    assert d.p_hide == 1.0 and d.p_show == 1.0
