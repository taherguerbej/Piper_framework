"""Tests for the read-only left-arm state statistics."""

from __future__ import annotations

import pytest
import torch

from isaac_so_arm101.teacher_compat.left_state_stats import LeftStateStats

N, J = 4, 2


def _limits(lo=-1.0, hi=1.0, factor=0.9):
    hard = torch.zeros(N, J, 2)
    hard[..., 0], hard[..., 1] = lo, hi
    mean, rng = (lo + hi) / 2, (hi - lo)
    soft = torch.zeros(N, J, 2)
    soft[..., 0], soft[..., 1] = mean - 0.5 * rng * factor, mean + 0.5 * rng * factor
    return hard, soft


def _all_valid():
    return torch.ones(N, dtype=torch.bool)


def test_mid_range_is_half_a_range_from_either_limit():
    s = LeftStateStats(*_limits())
    s.update(torch.zeros(N, J), _all_valid())
    row = s.summary()[0]
    assert row["mean_norm_pos"] == pytest.approx(0.5)
    assert row["mean_dist_to_limit_norm"] == pytest.approx(0.5)
    assert row["frac_inside_soft_envelope"] == pytest.approx(1.0)
    assert row["max_excursion_beyond_soft_rad"] == pytest.approx(0.0)


def test_pinned_at_a_hard_limit_reads_zero_distance_and_outside_the_envelope():
    s = LeftStateStats(*_limits())
    s.update(torch.full((N, J), 1.0), _all_valid())
    row = s.summary()[0]
    assert row["mean_dist_to_limit_norm"] == pytest.approx(0.0)
    assert row["frac_outside_soft_envelope"] == pytest.approx(1.0)
    # 0.9 envelope on [-1, 1] ends at 0.9, so q = 1.0 is 0.1 rad beyond it
    assert row["max_excursion_beyond_soft_rad"] == pytest.approx(0.1)


def test_exactly_on_the_soft_boundary_counts_as_inside():
    s = LeftStateStats(*_limits())
    s.update(torch.full((N, J), 0.9), _all_valid())
    assert s.summary()[0]["frac_inside_soft_envelope"] == pytest.approx(1.0)


def test_fractions_are_complementary_and_track_a_mixture():
    s = LeftStateStats(*_limits())
    q = torch.zeros(N, J)
    q[:2] = 0.95  # outside the 0.9 envelope
    s.update(q, _all_valid())
    row = s.summary()[0]
    assert row["frac_inside_soft_envelope"] == pytest.approx(0.5)
    assert row["frac_inside_soft_envelope"] + row["frac_outside_soft_envelope"] == pytest.approx(1.0)


def test_invalid_environments_are_excluded():
    """Envs that reset this step hold post-reset state and must not enter the statistics."""
    s = LeftStateStats(*_limits())
    q = torch.zeros(N, J)
    q[2:] = 1.0
    valid = torch.tensor([True, True, False, False])
    s.update(q, valid)
    row = s.summary()[0]
    assert row["n_samples"] == 2
    assert row["mean_dist_to_limit_norm"] == pytest.approx(0.5)


def test_no_valid_environments_is_a_no_op():
    s = LeftStateStats(*_limits())
    s.update(torch.zeros(N, J), torch.zeros(N, dtype=torch.bool))
    assert s.summary()[0]["n_samples"] == 0


def test_min_and_max_track_extremes_across_steps():
    s = LeftStateStats(*_limits())
    s.update(torch.zeros(N, J), _all_valid())
    s.update(torch.full((N, J), 0.99), _all_valid())
    row = s.summary()[0]
    assert row["min_dist_to_limit_norm"] == pytest.approx(0.005)
    assert row["max_dist_to_limit_norm"] == pytest.approx(0.5)
    assert row["q_min_rad"] == pytest.approx(0.0)
    assert row["q_max_rad"] == pytest.approx(0.99)


def test_histogram_is_normalised_and_lands_in_the_right_bin():
    s = LeftStateStats(*_limits(), n_bins=10)
    s.update(torch.zeros(N, J), _all_valid())  # norm_pos 0.5 -> bin 5
    hist = s.summary()[0]["hist"]
    assert sum(hist) == pytest.approx(1.0)
    assert hist[5] == pytest.approx(1.0)


def test_histogram_overlap_is_one_for_identical_and_zero_for_disjoint():
    a = [1.0, 0.0, 0.0]
    b = [0.0, 0.0, 1.0]
    assert LeftStateStats.histogram_overlap(a, a) == pytest.approx(1.0)
    assert LeftStateStats.histogram_overlap(a, b) == pytest.approx(0.0)
    assert LeftStateStats.histogram_overlap([0.5, 0.5, 0.0], [0.0, 0.5, 0.5]) == pytest.approx(0.5)


def test_rejects_mismatched_limit_shapes():
    hard, soft = _limits()
    with pytest.raises(ValueError):
        LeftStateStats(hard, soft[:, :1])
