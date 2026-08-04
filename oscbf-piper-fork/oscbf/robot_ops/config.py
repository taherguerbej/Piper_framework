"""READ-ONLY module: shared constants and barrier-set dataclasses.

Single place to change the EE box, table margins, class-K gains and loop
defaults. Values mirror the validated runners:
  * SMOOTH_BARRIERS matches run_filtered_smooth.py (the current smooth demo)
  * RANDOM_BARRIERS matches run_filtered_random_self_ext_col_v3.py (alpha=4h,
    wide box) - the validated random-demo settings from the handoff.

The setpoint leash is NOT redefined here: its source of truth is
PiperRealEnv.setpoint_leash (0.05 rad). Read it off the env instance.
"""

from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True)
class BarrierSet:
    """The standard barrier family: joint limits + EE box + table (dense
    spheres) + self-collision pairs + base keep-out.

    alpha_gain is the class-K gain in alpha(h) = alpha_gain * h.
    objective: 'task' (operational-space) or 'identity' (joint-space min-norm).
    """

    ee_min: tuple[float, float, float]
    ee_max: tuple[float, float, float]
    margin: float = 0.02          # shrink applied to the EE box
    table_z: float = 0.0          # table surface height in base frame
    table_margin: float = 0.05    # extra clearance above the table
    alpha_gain: float = 10.0
    objective: str = "task"


# The smooth demo's box (run_filtered_smooth.py main()).
SMOOTH_BARRIERS = BarrierSet(
    ee_min=(0.05, -0.36, 0.05),
    ee_max=(0.32, 0.20, 0.50),
    alpha_gain=10.0,
)

# The v3 random demo's box + alpha (run_filtered_random_self_ext_col_v3.py).
# Handoff tuning study: alpha ~ 4 (3-8 acceptable band) for hardware.
RANDOM_BARRIERS = BarrierSet(
    ee_min=(-0.42, -0.36, -0.05),
    ee_max=(0.42, 0.36, 0.60),
    alpha_gain=4.0,
)


# ------------------------------- loop defaults (one place, echoed by the CLI)
CAN_PORT_DEFAULT = "can0"

SMOOTH_DT = 0.005          # 200 Hz  (run_filtered_smooth.py default)
SMOOTH_QDOT_MAX = 0.25
SMOOTH_ACCEL_MAX = 0.5     # rad/s^2 slew limit on the executed command
SMOOTH_SIGMA = 0.12        # OU noise scale (gentle)
SMOOTH_SEG_TIME = 3.0      # min-jerk waypoint segment duration (s)

RANDOM_DT = 0.01           # 100 Hz  (v3 default)
RANDOM_QDOT_MAX = 0.3
RANDOM_SIGMA = 0.25

HEALTH_CHECK_EVERY = 200   # loop steps between check_health() probes (real)


# ------------------------------- per-arm soft joint-limit overrides (B5)
# Keyed by USB ADAPTER SERIAL (the same identities as can_ports.ARM_SERIALS),
# never by canN — interface names are assigned by USB enumeration order and
# move between boots, so keying a SAFETY limit on them would silently apply the
# clamp to the wrong arm.
#
# LEFT/camera arm: j6 meets physical resistance at +1.401 rad, INSIDE its
# +/-2.094 firmware window (CALIBRATION_REPORT_j6.md sec.4). Cause unconfirmed —
# most likely ZED cable drag, since that arm is the one carrying the camera.
# Exceeding a cable limit fails silently as connector strain and intermittent
# CAN faults, so the clamp sits 0.10 rad short of the observed resistance.
#
# RIGHT/reach arm: deliberately NO override. Post-re-zero its +/-2.094 window
# sits entirely inside physical travel (faces +2.270 / -3.717, sec.8).
#
# Format: {adapter_serial: {joint_index_0based: (lower_or_None, upper_or_None)}}
ARM_JOINT_LIMIT_OVERRIDES: dict[str, dict[int, tuple[float | None, float | None]]] = {
    "003E00365746570F20383839": {5: (None, 1.30)},   # LEFT/camera, j6 max
}

J6_INDEX = 5


def joint_limit_override(serial: str | None) -> dict[int, tuple]:
    """Overrides for the arm behind this adapter serial ({} if none/unknown)."""
    if not serial:
        return {}
    return ARM_JOINT_LIMIT_OVERRIDES.get(serial, {})


def joint_limit_override_for_arm(arm: str) -> dict[int, tuple]:
    """Overrides for the logical "left"/"right" arm, WITHOUT touching hardware.

    The clamp encodes a physical fact about a specific arm, so it must apply in
    sim too — a recording that drives LEFT j6 past +1.30 is unreplayable on the
    real rig. Resolves via can_ports.ARM_SERIALS (serial -> arm), so no CAN
    adapter needs to be present.
    """
    from oscbf.dual_arm.can_ports import ARM_SERIALS

    for serial, which in ARM_SERIALS.items():
        if which == arm and serial in ARM_JOINT_LIMIT_OVERRIDES:
            return ARM_JOINT_LIMIT_OVERRIDES[serial]
    return {}


def arm_joint_limits(robot, arm: str, *, verbose: bool = False):
    """(lower, upper) for `arm`, with any soft override applied. None if no override."""
    ov = joint_limit_override_for_arm(arm)
    if not ov:
        return None
    return apply_limit_override(robot.joint_lower_limits, robot.joint_upper_limits,
                                ov, label=arm.upper(), verbose=verbose)


def joint_limit_override_for_port(can_port: str | None) -> dict[int, tuple]:
    """Overrides for whichever arm is currently on `can_port`.

    Resolves port -> adapter serial at call time, so the clamp follows the arm
    even when canN has been reshuffled by USB enumeration.
    """
    if not can_port:
        return {}
    from oscbf.dual_arm.can_ports import can_interface_serials

    return joint_limit_override(can_interface_serials().get(can_port))


def apply_limit_override(q_min, q_max, overrides: dict[int, tuple], *,
                         label: str = "", verbose: bool = True):
    """Clamp (q_min, q_max) in place-ish; returns the tightened copies."""
    import numpy as np

    q_min = np.array(q_min, dtype=float, copy=True)
    q_max = np.array(q_max, dtype=float, copy=True)
    for j, (lo, hi) in overrides.items():
        if lo is not None:
            q_min[j] = max(float(q_min[j]), float(lo))
        if hi is not None:
            q_max[j] = min(float(q_max[j]), float(hi))
        if verbose:
            print(f"[config] soft joint-limit override{' ' + label if label else ''}: "
                  f"j{j + 1} -> [{q_min[j]:+.4f}, {q_max[j]:+.4f}] rad")
    return q_min, q_max
