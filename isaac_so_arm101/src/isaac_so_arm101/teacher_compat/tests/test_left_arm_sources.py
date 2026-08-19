"""Tests for the P0.2 left-arm sources (conditions A-D).

The properties that matter are the ones the experiment's validity rests on: condition A
must be an untouched pass-through (or it is not a control), and conditions C/D must be
clamp-legal (or a "safe scripted sweep" is neither safe nor a sweep).
"""

from __future__ import annotations

import math

import pytest
import torch

from isaac_so_arm101.teacher_compat import contract as C
from isaac_so_arm101.teacher_compat import left_arm_sources as L

DT = 1.0 / 30.0
N = 8
# The rate limit is enforced exactly on the internal float32 command; these tests read it
# back through the action round-trip (divide by 0.5, multiply by 0.5), so the comparison
# needs a float32-sized tolerance rather than an exact one.
RATE_TOL = 1e-6


def _limits(lo: float = -2.0, hi: float = 2.0):
    return torch.full((N, 6), lo), torch.full((N, 6), hi)


def _q_start():
    return torch.tensor(C.Q_DEFAULT_LEFT).expand(N, 6).clone()


def _roll(src: L.LeftArmSource, steps: int, teacher: torch.Tensor | None = None):
    """Run a source for ``steps`` and return the stacked normalised actions."""
    teacher = torch.zeros(N, 6) if teacher is None else teacher
    q = _q_start()
    src.reset(None, q)
    out = []
    for k in range(steps):
        a = src(k, teacher, q)
        out.append(a.clone())
        q = C.q_des_left_from_action(a)  # perfect tracking stand-in
    return torch.stack(out)


# --- condition A ------------------------------------------------------------


def test_condition_a_is_an_exact_pass_through():
    src = L.TeacherLeftArm(N, "cpu")
    src.reset(None, _q_start())
    teacher = torch.randn(N, 6) * 12.0  # v3 really does emit |a| ~ 10-12 (STRATEGY §4.4)
    out = src(0, teacher, _q_start())
    assert torch.equal(out, teacher), "condition A must not clamp, filter or rescale anything"


def test_condition_a_preserves_saturated_actions():
    """A is the control: v3's saturation is part of the baseline and must survive."""
    src = L.TeacherLeftArm(N, "cpu")
    teacher = torch.full((N, 6), 11.5)
    assert src(0, teacher, _q_start()).abs().max().item() == pytest.approx(11.5)


# --- condition B ------------------------------------------------------------


def test_condition_b_respects_the_infinity_norm_bound():
    delta = 0.2
    src = L.PerturbedTeacherLeftArm(N, "cpu", delta_inf=delta, dt=DT)
    teacher = torch.zeros(N, 6)
    actions = _roll(src, 600, teacher)
    assert actions.abs().max().item() <= delta + 1e-6


def test_condition_b_with_zero_delta_reduces_to_condition_a():
    src = L.PerturbedTeacherLeftArm(N, "cpu", delta_inf=0.0, dt=DT)
    src.reset(None, _q_start())
    teacher = torch.randn(N, 6)
    for k in range(50):
        assert torch.allclose(src(k, teacher, _q_start()), teacher, atol=1e-7)


def test_condition_b_is_smooth_not_per_step_dither():
    """The perturbation is slewed; a 30 Hz i.i.d. jitter would be absorbed by the plant."""
    src = L.PerturbedTeacherLeftArm(N, "cpu", delta_inf=0.4, dt=DT, tau_s=0.25)
    actions = _roll(src, 300)
    step_change = (actions[1:] - actions[:-1]).abs().max().item()
    assert step_change < 0.4, "consecutive perturbations must not jump the full bound"


def test_condition_b_is_reproducible_across_instances_with_the_same_seed():
    a = _roll(L.PerturbedTeacherLeftArm(N, "cpu", delta_inf=0.3, dt=DT, seed=7), 120)
    b = _roll(L.PerturbedTeacherLeftArm(N, "cpu", delta_inf=0.3, dt=DT, seed=7), 120)
    assert torch.equal(a, b)


def test_condition_b_differs_with_a_different_seed():
    a = _roll(L.PerturbedTeacherLeftArm(N, "cpu", delta_inf=0.3, dt=DT, seed=1), 120)
    b = _roll(L.PerturbedTeacherLeftArm(N, "cpu", delta_inf=0.3, dt=DT, seed=2), 120)
    assert not torch.equal(a, b)


# --- condition C ------------------------------------------------------------


def test_condition_c_respects_the_rate_limit():
    q_min, q_max = _limits()
    src = L.ScriptedSweepLeftArm(
        N, "cpu", amplitude_rad=0.5, dt=DT, joints=(0,), q_min=q_min, q_max=q_max
    )
    actions = _roll(src, 400)
    q = C.q_des_left_from_action(actions)
    d = (q[1:] - q[:-1]).abs().max().item()
    assert d <= L.DEPLOY_RATE_LIMIT_RAD_PER_STEP + RATE_TOL


def test_condition_c_respects_joint_limits():
    q_min = torch.full((N, 6), -1.05)
    q_max = torch.full((N, 6), 1.0)
    src = L.ScriptedSweepLeftArm(
        N, "cpu", amplitude_rad=1.5, dt=DT, period_s=30.0, joints=(0,), q_min=q_min, q_max=q_max
    )
    q = C.q_des_left_from_action(_roll(src, 500))
    assert q.min().item() >= -1.05 - 1e-6
    assert q.max().item() <= 1.0 + 1e-6


def test_condition_c_only_moves_the_selected_joints():
    src = L.ScriptedSweepLeftArm(N, "cpu", amplitude_rad=0.3, dt=DT, joints=(0, 3))
    q = C.q_des_left_from_action(_roll(src, 400))
    moved = (q.amax(dim=0) - q.amin(dim=0)).squeeze(0) if q.dim() == 3 else (q.amax(dim=0) - q.amin(dim=0))
    moved = moved[0]  # per-joint travel for env 0
    assert moved[0] > 1e-3 and moved[3] > 1e-3
    for j in (1, 2, 4, 5):
        assert moved[j] < 1e-9, f"joint {j} moved but was not selected"


def test_condition_c_auto_period_is_rate_feasible():
    for amp in (0.1, 0.3, 0.5, 0.8):
        src = L.ScriptedSweepLeftArm(N, "cpu", amplitude_rad=amp, dt=DT)
        assert src.is_rate_feasible, f"auto period must be feasible at amplitude {amp}"


def test_condition_c_flags_an_infeasible_hand_set_period():
    """A large amplitude at a short period is clipped to a triangle wave — say so."""
    src = L.ScriptedSweepLeftArm(N, "cpu", amplitude_rad=0.5, dt=DT, period_s=5.0)
    assert not src.is_rate_feasible


def test_condition_c_min_feasible_period_matches_the_documented_bound():
    """+/-0.5 rad at the 0.15 rad/s clamp needs ~21 s — longer than the 20 s episode."""
    t = L.ScriptedSweepLeftArm.min_feasible_period_s(0.5, DT, L.DEPLOY_RATE_LIMIT_RAD_PER_STEP)
    assert t == pytest.approx(2 * math.pi * 0.5 / 0.15, rel=1e-6)
    assert t > 20.0


def test_condition_c_is_deterministic():
    a = _roll(L.ScriptedSweepLeftArm(N, "cpu", amplitude_rad=0.3, dt=DT), 200)
    b = _roll(L.ScriptedSweepLeftArm(N, "cpu", amplitude_rad=0.3, dt=DT), 200)
    assert torch.equal(a, b), "condition C is scripted; it must not depend on any RNG"


# --- condition D ------------------------------------------------------------


def test_condition_d_respects_rate_limit_and_joint_limits():
    q_min = torch.full((N, 6), -1.4)
    q_max = torch.full((N, 6), 1.2)
    src = L.RandomSearchLeftArm(
        N, "cpu", sigma_rad=0.6, tau_s=2.0, dt=DT, q_min=q_min, q_max=q_max, seed=3
    )
    q = C.q_des_left_from_action(_roll(src, 800))
    assert (q[1:] - q[:-1]).abs().max().item() <= L.DEPLOY_RATE_LIMIT_RAD_PER_STEP + RATE_TOL
    assert q.min().item() >= -1.4 - 1e-6 and q.max().item() <= 1.2 + 1e-6


def test_condition_d_only_moves_the_selected_joints():
    src = L.RandomSearchLeftArm(N, "cpu", sigma_rad=0.4, tau_s=1.0, dt=DT, joints=(0, 1), seed=5)
    q = C.q_des_left_from_action(_roll(src, 400))
    travel = (q.amax(dim=0) - q.amin(dim=0))[0]
    assert travel[0] > 1e-3 and travel[1] > 1e-3
    for j in (2, 3, 4, 5):
        assert travel[j] < 1e-9


def test_condition_d_mean_reverts_and_stays_bounded():
    src = L.RandomSearchLeftArm(N, "cpu", sigma_rad=0.3, tau_s=1.5, dt=DT, joints=(0,), seed=11)
    q = C.q_des_left_from_action(_roll(src, 2000))
    excursion = (q[..., 0] - C.Q_DEFAULT_LEFT[0]).abs().max().item()
    assert excursion < 6.0 * 0.3, "an OU process about the default must not run away"


def test_condition_d_is_reproducible_with_the_same_seed():
    a = _roll(L.RandomSearchLeftArm(N, "cpu", sigma_rad=0.3, tau_s=1.0, dt=DT, seed=4), 300)
    b = _roll(L.RandomSearchLeftArm(N, "cpu", sigma_rad=0.3, tau_s=1.0, dt=DT, seed=4), 300)
    assert torch.equal(a, b)


# --- reset semantics --------------------------------------------------------


@pytest.mark.parametrize("factory", [
    lambda: L.ScriptedSweepLeftArm(N, "cpu", amplitude_rad=0.3, dt=DT),
    lambda: L.RandomSearchLeftArm(N, "cpu", sigma_rad=0.3, tau_s=1.0, dt=DT, seed=2),
])
def test_partial_reset_only_touches_the_given_envs(factory):
    """Isaac Lab resets envs individually as they time out — a full reset would corrupt
    the still-running episodes."""
    src = factory()
    q = _q_start()
    src.reset(None, q)
    for k in range(50):
        src(k, torch.zeros(N, 6), q)
    before = src._q_cmd.clone()
    env_ids = torch.tensor([1, 4])
    q_new = _q_start()
    q_new[env_ids] = 0.123
    src.reset(env_ids, q_new)
    assert torch.allclose(src._q_cmd[env_ids], torch.full((2, 6), 0.123))
    keep = torch.tensor([0, 2, 3, 5, 6, 7])
    assert torch.equal(src._q_cmd[keep], before[keep])


def test_clamp_legal_sources_start_from_the_measured_pose():
    """Starting at Q_DEFAULT instead would command a jump on the first step of every
    episode, since reset randomises left_joint1 by +/-0.6 rad."""
    src = L.ScriptedSweepLeftArm(N, "cpu", amplitude_rad=0.3, dt=DT)
    q = _q_start()
    q[:, 0] = -1.6
    src.reset(None, q)
    first = C.q_des_left_from_action(src(0, torch.zeros(N, 6), q))
    assert (first[:, 0] - (-1.6)).abs().max().item() <= L.DEPLOY_RATE_LIMIT_RAD_PER_STEP + RATE_TOL


# --- labels / bookkeeping ---------------------------------------------------


def test_labels_and_params_identify_the_condition():
    assert L.TeacherLeftArm(N, "cpu").label == "A"
    assert L.PerturbedTeacherLeftArm(N, "cpu", delta_inf=0.1, dt=DT).label == "B(delta=0.1)"
    assert L.ScriptedSweepLeftArm(N, "cpu", amplitude_rad=0.3, dt=DT).condition == "C"
    assert L.RandomSearchLeftArm(N, "cpu", sigma_rad=0.3, tau_s=1.0, dt=DT).params["sigma_rad"] == 0.3
