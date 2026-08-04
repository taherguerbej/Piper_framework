"""MOTION module: the single source of truth for HOME and filtered homing.

Ported verbatim in behavior from run_filtered_smooth.py (_HomingConfig /
_go_home, the H6 fixes): OPEN home pose, relaxed (limits + table) filter,
kp=0.8 P-controller, max_steps=2400 (12 s @ 200 Hz), setpoint re-anchored
before AND after. The MAIN loop always uses the FULL filter; only homing
and the parking move in `off` use the relaxed one.
"""

from __future__ import annotations

import logging
import time

import numpy as np

from oscbf.sim_to_real.control_loop import joint_space_p_controller

log = logging.getLogger("robot_ops.homing")

# Open, non-singular "ready" pose: elbow up and forward, well clear of the
# table, self-collision, and base keep-out (H6 FIX 2 - barrier margins at this
# pose: TABLE +0.021, SELF +0.081, BASE +0.112, all clear).
# j6 = -0.7282: wrist-roll set so the gripper axis is horizontal at home. Valid
# for BOTH arms since the right j6 firmware frame was re-zeroed to match the left
# (2026-07-23, see ZERO_SET_FINDINGS.md); before that, this value would have put
# the two grippers at different physical orientations.
HOME_POSE_OPEN = np.array([0.0, 0.5, -0.5, 0.0, 0.1, -0.7282])

# Measured bench-rest pose (compact). Used by `off` as the parking target
# before the explicit power_off. NOT reachable under the FULL filter
# (conservative sphere margins); park under the relaxed homing filter only.
REST_POSE_COMPACT = np.array([-0.1281, -0.0224, -0.0673, 0.0, 0.262, -0.5089])

"""Step budget: 3600 = 18 s @ 200 Hz.

Raised from 2400 (12 s) on 2026-07-27. A dual_home run stopped 0.111 rad short
with the joint still converging and mean deflection ~0.004 — it ran out of
STEPS, not out of room. The worst case is the full j6 sweep: 2.28 rad of travel
at qdot_max=0.2 needs ~11.4 s of pure motion, which the old 12 s budget barely
covered and any filter slowdown pushed over. 18 s leaves real headroom.
"""
HOMING_MAX_STEPS = 3600
HOMING_TOL = 0.03         # rad, per-joint max error
# Mean per-joint filter deflection above which a shortfall is read as "a
# barrier is holding this joint" rather than "it needed more time". Sized off
# the observed converging case (~0.004 rad/s) with an order of magnitude of
# headroom.
BLOCKED_DEFLECTION = 0.05  # rad/s
HOMING_KP = 0.8


def go_home(env, cbf_home, dt: float, qdot_max: float,
            home: np.ndarray = HOME_POSE_OPEN,
            kp: float = HOMING_KP, max_steps: int = HOMING_MAX_STEPS,
            tol: float = HOMING_TOL, is_real: bool = True) -> bool:
    """Ease the arm to `home` under the RELAXED filter, then re-anchor.

    MOTION: drives the arm. cbf_home must be the relaxed homing filter from
    barriers.build_homing_cbf (limits + table only). Returns True if home was
    reached within tol. is_real=False advances the sim clock instead of
    sleeping.
    """
    print(f"[home] easing to {np.round(home, 3).tolist()} under relaxed "
          f"filter (limits+table), kp={kp}, cap {max_steps} steps...")
    if hasattr(env, "reset_setpoint"):
        env.reset_setpoint()
    brain = joint_space_p_controller(home, kp=kp, qdot_clip=qdot_max)

    deflection_sum = np.zeros(6)
    step = 0
    while step < max_steps:
        q = np.asarray(env.get_joint_state(), float)
        if np.max(np.abs(home - q)) < tol:
            break
        qdot_des = np.asarray(brain(q), float)
        qdot_safe = np.asarray(cbf_home.safety_filter(q, qdot_des), float)
        deflection_sum += np.abs(qdot_safe - qdot_des)
        env.apply_control(qdot_safe)
        if is_real:
            time.sleep(dt)  # reality steps itself; we pace the commands
        else:
            env.step()      # sim advances its own clock
        step += 1

    if hasattr(env, "reset_setpoint"):
        env.reset_setpoint()

    residual = home - np.asarray(env.get_joint_state(), float)
    err = float(np.max(np.abs(residual)))
    if err < tol:
        print(f"[home] reached home (max err {err:.3f} rad) in {step} steps.")
        return True

    mean_deflection = deflection_sum / max(step, 1)
    stalled = int(np.argmax(np.abs(residual)))
    print(f"[home] WARNING: stopped {err:.3f} rad short after {step} steps.")
    print(f"[home]   per-joint residual (home - actual): "
          f"{np.round(residual, 3).tolist()} rad")
    print(f"[home]   mean per-joint filter deflection:   "
          f"{np.round(mean_deflection, 4).tolist()} rad/s")
    print(f"[home]   most-stalled joint: j{stalled + 1} "
          f"(residual {residual[stalled]:+.3f} rad, "
          f"mean deflection {mean_deflection[stalled]:.4f} rad/s)")

    # (B2) State the diagnosis outright. The operator should not have to infer
    # "ran out of steps" vs "blocked" from two arrays of numbers.
    ran_out = step >= max_steps
    blocked = mean_deflection[stalled] > BLOCKED_DEFLECTION
    if ran_out and not blocked:
        need = err / max(qdot_max, 1e-9)
        print(f"[home]   DIAGNOSIS: STILL CONVERGING — hit the {max_steps}-step "
              f"budget with the filter barely engaged "
              f"(deflection {mean_deflection[stalled]:.4f} < "
              f"{BLOCKED_DEFLECTION}). It was not blocked, it ran out of time; "
              f"the remaining {err:.3f} rad needs ~{need:.1f} s more at "
              f"qdot_max={qdot_max}.")
        print(f"[home]   ACTION: re-run home (it resumes from here), or raise "
              f"max_steps.")
    elif blocked:
        print(f"[home]   DIAGNOSIS: BLOCKED — the filter is actively holding j"
              f"{stalled + 1} back (mean deflection "
              f"{mean_deflection[stalled]:.4f} >= {BLOCKED_DEFLECTION}). A "
              f"barrier (table, self-collision, or joint limit) is in the way, "
              f"so more steps will NOT help.")
        print(f"[home]   ACTION: check for an obstruction and hand-position the "
              f"arm clear with it disabled; do not just re-run.")
    else:
        print(f"[home]   DIAGNOSIS: converged to within {err:.3f} rad but not "
              f"the {tol} rad tolerance, without exhausting the step budget — "
              f"the P-controller's tail has flattened. Usually benign.")
    return False
