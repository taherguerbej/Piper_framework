"""The deployment bridge's arithmetic, with no Isaac Lab import.

Split out of ``dual_piper_bridge_action.py`` for one reason: importing anything from
``isaaclab`` pulls in ``isaacsim`` and requires a live ``SimulationApp``, so a module
that imports it cannot be exercised by the ordinary test suite. (Same constraint that
made ``teacher_compat/`` a separate package.) These two functions are the part of D2
that has to be right, so they live where a plain ``pytest`` run can reach them, and the
action term calls exactly these -- there is no second copy of the arithmetic.

Spec: STAGE0_MODULAR_SPEC_2026-08-24.md §2.2, as corrected by
``p05_results/d2_bridge/D2_RESULTS_2026-08-24.md``.
"""

from __future__ import annotations

import torch


def bridge_position_target(
    q_des: torch.Tensor,
    q_meas: torch.Tensor,
    k_bridge: float,
    qdot_max: float,
    dt: float,
    base: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One bridge tick: ``(q_cmd, qdot_cmd)``.

    Args:
        q_des: latched policy target, shape ``(N, J)``.
        q_meas: measured joint position this physics step, shape ``(N, J)``.
        k_bridge: proportional gain (deploy ``K_BRIDGE``).
        qdot_max: symmetric velocity clamp [rad/s] (deploy ``--qdot-max``).
        dt: integration step [s] -- the *physics* step, not the policy step.
        base: what the velocity increment is added to. ``None`` means ``q_meas``,
            which is §2.2 as literally written and is wrong (see
            ``integrate_from`` on the cfg). Passing the previous ``q_cmd`` makes the
            reference an integrator, which is what a velocity servo actually is.

    Returns:
        ``q_cmd`` (position target for this physics step) and ``qdot_cmd`` (the clamped
        velocity it corresponds to, for logging and saturation diagnostics).

    The velocity law is feedback on **measured** position either way; only what the
    increment lands on changes.
    """
    qdot_cmd = torch.clamp(k_bridge * (q_des - q_meas), -qdot_max, qdot_max)
    if base is None:
        base = q_meas
    return base + qdot_cmd * dt, qdot_cmd


def apply_anti_windup(
    q_cmd: torch.Tensor, q_meas: torch.Tensor, max_lead: torch.Tensor | None
) -> torch.Tensor:
    """Bound ``|q_cmd - q_meas|`` per joint. ``max_lead=None`` disables it.

    The cap is ``effort_limit / stiffness``: the lead at which the implicit PD already
    commands its full torque, so clamping there costs no authority and bounds the travel
    an integrating reference can store against a blocked joint.

    Must be applied to the value that is fed back in as the next step's ``base``, not
    only to the emitted target -- otherwise the integrator keeps climbing behind the
    clamp and the wind-up is merely hidden.
    """
    if max_lead is None:
        return q_cmd
    return torch.clamp(q_cmd, q_meas - max_lead, q_meas + max_lead)
