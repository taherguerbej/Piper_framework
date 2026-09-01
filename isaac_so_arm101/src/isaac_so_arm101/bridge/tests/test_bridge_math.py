"""D2 bridge arithmetic — both integration bases and the anti-windup clamp.

These run without a SimulationApp, which is why the arithmetic lives in ``bridge_math``
(see that module's docstring). The plant-level behaviour they imply is measured in
``scripts/analysis/bridge_step_response.py``; what is asserted here is that the
arithmetic itself is what those measurements assumed.

The §2.2-verbatim mode (``base=None``) is tested deliberately: it is wrong and is not
the default any more, but it stays reproducible, and a silent change to it would
invalidate the recorded comparison.
"""

import pytest
import torch

from isaac_so_arm101.bridge.bridge_math import (
    apply_anti_windup,
    bridge_position_target,
)
from isaac_so_arm101.bridge.deploy_bridge_constants import deploy_bridge

K, VMAX, DT = 5.0, 0.15, 1.0 / 60.0
SAT_BAND = VMAX / K          # 0.03 rad


def t(*v):
    return torch.tensor([list(v)], dtype=torch.float64)


# --------------------------------------------------------------- the gains


def test_gains_come_from_the_deploy_source_not_from_literals():
    """The constants this file uses must be the ones the deployed bridge uses."""
    b = deploy_bridge()
    assert b.k_bridge == K
    assert b.qdot_max == VMAX
    assert "dual_policy_deploy.py:" in b.cite("k_bridge")
    assert "dual_policy_deploy.py:" in b.cite("qdot_max")


# --------------------------------------------------- the velocity law itself


@pytest.mark.parametrize("base_is_meas", [True, False])
def test_velocity_saturates_at_qdot_max_outside_the_band(base_is_meas):
    q_meas, q_des = t(0.0), t(0.5)
    base = None if base_is_meas else q_meas.clone()
    _, qdot = bridge_position_target(q_des, q_meas, K, VMAX, DT, base=base)
    assert qdot.item() == pytest.approx(VMAX)


def test_velocity_is_proportional_inside_the_band():
    """§2.2's deceleration shape: proportional once |q_des - q| < qdot_max/K_BRIDGE."""
    err = 0.5 * SAT_BAND
    _, qdot = bridge_position_target(t(err), t(0.0), K, VMAX, DT)
    assert qdot.item() == pytest.approx(K * err)
    assert qdot.item() < VMAX


def test_the_saturation_boundary_is_exactly_qdot_max_over_k_bridge():
    just_in = bridge_position_target(t(SAT_BAND * 0.999), t(0.0), K, VMAX, DT)[1].item()
    just_out = bridge_position_target(t(SAT_BAND * 1.001), t(0.0), K, VMAX, DT)[1].item()
    assert just_in < VMAX
    assert just_out == pytest.approx(VMAX)


def test_velocity_law_is_feedback_on_measured_position_in_both_modes():
    """Only the integration base differs; the velocity is always K*(q_des - q_meas)."""
    q_meas, q_des, far_base = t(0.10), t(0.12), t(9.0)
    _, v_meas = bridge_position_target(q_des, q_meas, K, VMAX, DT)
    _, v_cmd = bridge_position_target(q_des, q_meas, K, VMAX, DT, base=far_base)
    assert v_meas.item() == pytest.approx(v_cmd.item())


def test_sign_is_symmetric():
    _, up = bridge_position_target(t(1.0), t(0.0), K, VMAX, DT)
    _, dn = bridge_position_target(t(-1.0), t(0.0), K, VMAX, DT)
    assert up.item() == pytest.approx(VMAX)
    assert dn.item() == pytest.approx(-VMAX)


# ------------------------------------------------------- the two base modes


def test_measured_base_leads_by_exactly_one_increment():
    """§2.2 verbatim. This is the defect, asserted so it cannot change silently.

    The lead is pinned at qdot_cmd*dt, so the implicit PD's torque budget is
    stiffness*qdot_max*dt -- 0.43 N.m on right_joint2 (stiffness 170), against a
    25 N.m effort limit and a 5.6 N.m holding requirement. Hence the fall recorded in
    D2_RESULTS_2026-08-24.md §4.
    """
    q_meas = t(0.0)
    q_cmd, _ = bridge_position_target(t(0.5), q_meas, K, VMAX, DT)
    lead = (q_cmd - q_meas).item()
    assert lead == pytest.approx(VMAX * DT)
    assert 170.0 * lead == pytest.approx(0.425, abs=1e-3)   # N.m of torque authority


def test_measured_base_cannot_accumulate_however_long_it_runs():
    """However far behind the arm falls, the lead never grows. That is the whole bug."""
    q_des = t(0.5)
    for q in (0.0, 0.1, 0.2, 0.3, 0.4):
        q_meas = t(q)
        q_cmd, _ = bridge_position_target(q_des, q_meas, K, VMAX, DT)
        assert (q_cmd - q_meas).item() == pytest.approx(min(VMAX, K * (0.5 - q)) * DT)


def test_command_base_integrates_at_qdot_max_while_saturated():
    """The reference ramps at exactly qdot_max regardless of where the arm is."""
    q_des, q_meas = t(10.0), t(0.0)
    q_cmd = q_meas.clone()
    for n in range(1, 11):
        q_cmd, _ = bridge_position_target(q_des, q_meas, K, VMAX, DT, base=q_cmd)
        assert q_cmd.item() == pytest.approx(n * VMAX * DT)


def test_command_base_stops_moving_exactly_when_q_meas_reaches_q_des():
    """Zero steady-state error is a property of the arithmetic, not of the plant."""
    q_des = t(1.0)
    q_cmd, qdot = bridge_position_target(q_des, q_des.clone(), K, VMAX, DT, base=t(0.7))
    assert qdot.item() == pytest.approx(0.0)
    assert q_cmd.item() == pytest.approx(0.7)   # parks wherever the PD needs it


# ---------------------------------------------------------- the anti-windup


def test_anti_windup_disabled_is_a_no_op():
    q_cmd = t(5.0)
    assert torch.equal(apply_anti_windup(q_cmd, t(0.0), None), q_cmd)


def test_anti_windup_is_inert_below_the_cap():
    """Free motion never approaches the cap, so the clamp must not touch it."""
    cap = t(0.147059)
    q_cmd, q_meas = t(0.0507), t(0.0)      # the largest lead free motion demands
    assert torch.equal(apply_anti_windup(q_cmd, q_meas, cap), q_cmd)


def test_anti_windup_plateaus_at_the_cap_when_blocked():
    """A blocked joint: the reference must stop at exactly effort_limit/stiffness."""
    cap_value = 25.0 / 170.0
    cap, q_meas, q_des = t(cap_value), t(1.0), t(1.3)
    q_cmd = q_meas.clone()
    for _ in range(2000):                   # ~33 s at 60 Hz, joint pinned
        q_cmd, _ = bridge_position_target(q_des, q_meas, K, VMAX, DT, base=q_cmd)
        q_cmd = apply_anti_windup(q_cmd, q_meas, cap)
    assert (q_cmd - q_meas).item() == pytest.approx(cap_value)


def test_without_anti_windup_the_reference_runs_away_without_bound():
    """The control for the test above: same loop, clamp off."""
    q_meas, q_des = t(1.0), t(1.3)
    q_cmd = q_meas.clone()
    for _ in range(2000):
        q_cmd, _ = bridge_position_target(q_des, q_meas, K, VMAX, DT, base=q_cmd)
    assert (q_cmd - q_meas).item() == pytest.approx(2000 * VMAX * DT)   # 5.0 rad


def test_anti_windup_is_per_joint():
    """The cap is effort_limit/stiffness, which differs per joint (0.125 .. 1.25 rad)."""
    cap = t(0.125, 0.147059, 1.25)
    q_meas = t(0.0, 0.0, 0.0)
    q_cmd = t(5.0, 5.0, 5.0)
    out = apply_anti_windup(q_cmd, q_meas, cap)
    assert out.squeeze().tolist() == pytest.approx([0.125, 0.147059, 1.25])
