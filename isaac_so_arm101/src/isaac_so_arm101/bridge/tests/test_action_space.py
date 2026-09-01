"""D1 — the normalised action space (§2.1).

No SimulationApp: everything here derives from the URDF and the articulation cfg, which
is why ``action_space`` lives in this package. The one thing that genuinely needs a live
articulation -- that the sim's own ``soft_joint_pos_limits`` agree with the derivation --
is tested against a JSON artefact RECORDED by
``scripts/analysis/d1_action_space_check.py``, so it regresses without a GPU.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from isaac_so_arm101.bridge import (
    deploy_envelope,
    deploy_limit_overrides,
    envelope_from_soft_limits,
    normalised_to_q_des,
    q_to_normalised,
    read_soft_limit_factor,
    read_urdf_joint_limits,
    soft_limits,
    training_envelope,
)

ARMS = ("left", "right")
SIM_RECORD = (Path(__file__).resolve().parents[3].parent / "p05_results"
              / "d1_action_space" / "sim_soft_joint_pos_limits.json")

# §2.1's table. REVIEW-ONLY literals: nothing in the library reads these, and the
# assertions below are what keeps them honest. Printed to 4 dp in the spec, which is why
# the tolerance is 5e-5 and not 1e-9 -- see test_derived_c_s_match_the_spec_table.
SPEC_HARD_LO = np.array([-2.6180, 0.0000, -2.9670, -1.7450, -1.2200, -2.0944])
SPEC_HARD_HI = np.array([+2.6180, 3.1400, 0.0000, +1.7450, +1.2200, +2.0944])
SPEC_C = np.array([0.0000, 1.5700, -1.4835, 0.0000, 0.0000, 0.0000])
SPEC_S = np.array([2.3562, 1.4130, 1.3352, 1.5705, 1.0980, 1.8850])
SPEC_DP = 5e-5          # half a unit in the last place the spec prints


def envelopes():
    return {a: training_envelope(a) for a in ARMS}


# ------------------------------------------------------------ the derivation


def test_the_factor_is_read_from_the_articulation_cfg_not_typed():
    assert read_soft_limit_factor() == 0.9


def test_soft_limit_formula_matches_isaaclabs_own():
    """Mirrors articulation.py:1624-1631. Recomputed here from its stated definition."""
    lo, hi, f = np.array([-1.0, 0.0]), np.array([3.0, 2.0]), 0.9
    s_lo, s_hi = soft_limits(lo, hi, f)
    mean, rng = (lo + hi) / 2, hi - lo
    assert s_lo == pytest.approx(mean - 0.5 * rng * f, abs=1e-15)
    assert s_hi == pytest.approx(mean + 0.5 * rng * f, abs=1e-15)


def test_factor_one_reproduces_the_hard_limits():
    lo, hi = np.array([-2.618, 0.0]), np.array([2.618, 3.14])
    s_lo, s_hi = soft_limits(lo, hi, 1.0)
    assert s_lo == pytest.approx(lo, abs=1e-15)
    assert s_hi == pytest.approx(hi, abs=1e-15)


@pytest.mark.parametrize("arm", ARMS)
def test_urdf_hard_limits_match_the_spec_table(arm):
    _, lo, hi = read_urdf_joint_limits(prefix=f"{arm}_")
    assert np.asarray(lo) == pytest.approx(SPEC_HARD_LO, abs=1e-9)
    assert np.asarray(hi) == pytest.approx(SPEC_HARD_HI, abs=1e-9)


@pytest.mark.parametrize("arm", ARMS)
def test_derived_c_s_match_the_spec_table(arm):
    """§2.1's table, to the precision the table is written at.

    NOT to 1e-9, and it cannot be: the table prints 4 decimals, and two entries are
    genuinely rounded -- s(j3) is 1.33515 shown as 1.3352, s(j6) is 1.88496 shown as
    1.8850. Asserting 1e-9 against a 4-dp table would be asserting that the rounding did
    not happen. The exact identity is asserted separately below.
    """
    e = envelopes()[arm]
    assert e.c == pytest.approx(SPEC_C, abs=SPEC_DP)
    assert e.s == pytest.approx(SPEC_S, abs=SPEC_DP)


@pytest.mark.parametrize("arm", ARMS)
def test_c_and_s_are_exactly_the_midpoint_and_the_scaled_half_range(arm):
    """The exact statement, at float64 precision, that the 4-dp table can only approximate."""
    e = envelopes()[arm]
    assert e.c == pytest.approx(0.5 * (e.hard_lo + e.hard_hi), abs=1e-15)
    assert e.s == pytest.approx(e.factor * 0.5 * (e.hard_hi - e.hard_lo), abs=1e-15)


def test_the_two_arms_have_the_same_training_envelope():
    a, b = envelopes()["left"], envelopes()["right"]
    assert a.c == pytest.approx(b.c, abs=1e-12)
    assert a.s == pytest.approx(b.s, abs=1e-12)


# --------------------------------------------------------------- the mapping


@pytest.mark.parametrize("arm", ARMS)
def test_round_trip_recovers_q_across_the_envelope(arm):
    """q -> q_norm -> q_des is the identity for every q inside the box."""
    e = envelopes()[arm]
    rng = np.random.default_rng(0)
    for _ in range(200):
        u = rng.uniform(-1.0, 1.0, size=len(e.c))
        q = e.c + e.s * u
        assert e.to_q_des(e.to_q_norm(q)) == pytest.approx(q, abs=1e-9)
    # and the corners exactly
    for q in (e.soft_lo, e.soft_hi, e.c):
        assert e.to_q_des(e.to_q_norm(q)) == pytest.approx(q, abs=1e-9)


@pytest.mark.parametrize("arm", ARMS)
def test_zero_action_is_the_envelope_centre_per_joint(arm):
    e = envelopes()[arm]
    q = e.to_q_des(np.zeros(len(e.c)))
    assert q == pytest.approx(e.c, abs=1e-15)
    for j in range(len(e.c)):
        a = np.zeros(len(e.c))
        assert e.to_q_des(a)[j] == pytest.approx(0.5 * (e.soft_lo[j] + e.soft_hi[j]), abs=1e-15)


@pytest.mark.parametrize("arm", ARMS)
def test_unit_action_lands_exactly_on_the_soft_limits(arm):
    e = envelopes()[arm]
    n = len(e.c)
    assert e.to_q_des(+np.ones(n)) == pytest.approx(e.soft_hi, abs=1e-12)
    assert e.to_q_des(-np.ones(n)) == pytest.approx(e.soft_lo, abs=1e-12)


@pytest.mark.parametrize("arm", ARMS)
def test_nothing_representable_leaves_the_soft_box(arm):
    """The §2.1 guarantee: |a| <= 1 IS envelope legality, for any action whatsoever."""
    e = envelopes()[arm]
    rng = np.random.default_rng(1)
    a = rng.uniform(-50.0, 50.0, size=(5000, len(e.c)))
    q = np.stack([e.to_q_des(row) for row in a])
    assert (q >= e.soft_lo - 1e-12).all()
    assert (q <= e.soft_hi + 1e-12).all()


@pytest.mark.parametrize("arm", ARMS)
def test_the_soft_box_is_strictly_inside_the_hard_box(arm):
    e = envelopes()[arm]
    assert (e.soft_lo > e.hard_lo - 1e-15).all() and (e.soft_hi < e.hard_hi + 1e-15).all()
    assert (e.soft_hi - e.soft_lo) == pytest.approx(
        e.factor * (e.hard_hi - e.hard_lo), abs=1e-12)


# ------------------------------------------------------ the clip, in torch


def test_the_clip_is_live_under_wildly_illegal_actions():
    """a ~ U(-5, 5) must come back with |a_applied| <= 1 + 1e-6."""
    e = envelopes()["right"]
    c = torch.as_tensor(e.c, dtype=torch.float64)
    s = torch.as_tensor(e.s, dtype=torch.float64)
    g = torch.Generator().manual_seed(0)
    a = (torch.rand(4096, len(e.c), generator=g, dtype=torch.float64) * 10.0) - 5.0
    q_des, a_applied = normalised_to_q_des(a, c, s, clip=1.0)
    assert float(a_applied.abs().max()) <= 1.0 + 1e-6
    assert float((q_des - (c + s)).max()) <= 1e-12
    assert float((q_des - (c - s)).min()) >= -1e-12


def test_disabling_the_clip_disables_the_guarantee():
    """Stated as a test so the None option cannot be mistaken for harmless."""
    e = envelopes()["right"]
    c = torch.as_tensor(e.c, dtype=torch.float64)
    s = torch.as_tensor(e.s, dtype=torch.float64)
    a = torch.full((1, len(e.c)), 5.0, dtype=torch.float64)
    _, a_applied = normalised_to_q_des(a, c, s, clip=None)
    assert float(a_applied.abs().max()) == 5.0


def test_torch_and_numpy_paths_agree():
    e = envelopes()["right"]
    c, s = e.torch_c_s(dtype=torch.float64)
    rng = np.random.default_rng(3)
    a = rng.uniform(-2.0, 2.0, size=(64, len(e.c)))
    q_t, _ = normalised_to_q_des(torch.as_tensor(a, dtype=torch.float64), c, s)
    q_n = np.stack([e.to_q_des(row) for row in a])
    assert q_t.numpy() == pytest.approx(q_n, abs=1e-12)


def test_q_to_normalised_is_the_hold_action():
    e = envelopes()["right"]
    c, s = e.torch_c_s(dtype=torch.float64)
    q = torch.as_tensor(e.c + 0.3 * e.s, dtype=torch.float64).unsqueeze(0)
    a_hold = q_to_normalised(q, c, s)
    q_des, _ = normalised_to_q_des(a_hold, c, s)
    assert q_des.numpy() == pytest.approx(q.numpy(), abs=1e-12)


# ------------------------------------------- sim source vs the shared module


@pytest.mark.skipif(not SIM_RECORD.is_file(), reason="no recorded sim artefact")
def test_sim_soft_limits_agree_with_the_shared_module():
    """Sim-vs-module agreement, at the precision float32 storage permits.

    NOT 1e-9: the sim holds these as float32, whose resolution at 2.36 rad is ~2.4e-7,
    so a 1e-9 bar is below the storage precision and cannot be met by any correct
    implementation. Measured worst disagreement is 3.0e-7 rad, and
    ``d1_action_space_check.py`` decomposes it: Isaac Lab's formula re-run in float32 on
    the sim's OWN hard limits reproduces the sim's soft limits BIT-EXACTLY, so the whole
    residue is the URDF -> USD float32 conversion of the hard limits (3.1e-7), not a
    disagreement about the map.
    """
    rec = json.loads(SIM_RECORD.read_text())
    names = rec["joint_names"]
    soft = np.asarray(rec["soft_joint_pos_limits"], dtype=np.float64)
    assert rec["dtype"] == "torch.float32", "the tolerance below assumes float32 storage"
    urdf = envelopes()
    worst_c = worst_s = 0.0
    for j, n in enumerate(names):
        arm = n.split("_", 1)[0]
        e = urdf[arm]
        sim_e = envelope_from_soft_limits([n], soft[j:j + 1, 0], soft[j:j + 1, 1], e.factor)
        k = e.index(n)
        worst_c = max(worst_c, abs(sim_e.c[0] - e.c[k]))
        worst_s = max(worst_s, abs(sim_e.s[0] - e.s[k]))
    assert worst_c < 1e-6, f"c disagrees by {worst_c:.3e}"
    assert worst_s < 1e-6, f"s disagrees by {worst_s:.3e}"


@pytest.mark.skipif(not SIM_RECORD.is_file(), reason="no recorded sim artefact")
def test_recorded_sim_box_still_contains_the_default_pose():
    """A guard on the artefact itself: a box that excludes the reset pose is unusable."""
    rec = json.loads(SIM_RECORD.read_text())
    soft = np.asarray(rec["soft_joint_pos_limits"], dtype=np.float64)
    defaults = {"joint1": 0.0, "joint2": 0.8, "joint3": -1.2,
                "joint4": 0.0, "joint5": -0.6, "joint6": 0.0}
    for j, n in enumerate(rec["joint_names"]):
        d = defaults[n.split("_", 1)[1]]
        assert soft[j, 0] <= d <= soft[j, 1], f"{n}: default {d} outside {soft[j]}"


# -------------------------------- where the deployment box is NOT the same box


def test_deploy_and_training_envelopes_agree_on_every_joint_without_an_override():
    for arm in ARMS:
        t, d = training_envelope(arm), deploy_envelope(arm)
        ov = deploy_limit_overrides(arm)
        for j in range(len(t.c)):
            if j in ov:
                continue
            assert t.c[j] == pytest.approx(d.c[j], abs=1e-12)
            assert t.s[j] == pytest.approx(d.s[j], abs=1e-12)


def test_left_joint6_is_the_documented_exception_to_2_1s_same_box_claim():
    """§2.1 says the box is "identical for both arms" and "numerically the same box the
    deployment filter enforces". Both hold for 11 of 12 joints. `left_joint6` carries a
    +1.30 rad rig clamp (`ARM_JOINT_LIMIT_OVERRIDES`, the ZED cable), applied BEFORE the
    0.9 factor (`dual_config.py:52-55`), so it moves BOTH c and s.

    Asserted rather than merely written down, so that if the override is ever removed or
    mirrored into the URDF this test says so instead of quietly passing.
    """
    ov = deploy_limit_overrides("left")
    if not ov:
        pytest.skip("deployment repo not present; cross-check unavailable")
    assert ov == {5: (None, 1.30)}
    assert deploy_limit_overrides("right") == {}

    t, d = training_envelope("left"), deploy_envelope("left")
    assert t.c[5] == pytest.approx(0.0, abs=1e-12)
    assert t.s[5] == pytest.approx(0.9 * 2.0944, abs=1e-12)
    assert d.c[5] == pytest.approx(0.5 * (-2.0944 + 1.30), abs=1e-12)
    assert d.s[5] == pytest.approx(0.45 * (1.30 + 2.0944), abs=1e-12)
    # The training box reaches 0.75 rad past what the deployment filter allows.
    overhang = t.soft_hi[5] - d.soft_hi[5]
    assert overhang == pytest.approx(0.7547, abs=1e-3)


def test_right_arm_training_box_is_fully_deployment_legal():
    """The reacher is the 6-DOF policy, and it is unaffected by the left-arm clamp."""
    t, d = training_envelope("right"), deploy_envelope("right")
    assert (t.soft_lo >= d.soft_lo - 1e-12).all()
    assert (t.soft_hi <= d.soft_hi + 1e-12).all()
