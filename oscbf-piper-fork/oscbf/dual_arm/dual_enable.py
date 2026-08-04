"""Dual-arm ENABLE: reset + enable BOTH Pipers together, leave both holding.

The dual analogue of `python -m oscbf.robot_ops enable --can-port canX`, but
for the whole rig in one process:

    python -m oscbf.dual_arm.dual_enable
    python -m oscbf.dual_arm.dual_enable --can-left can0 --can-right can1  # if ports swapped

WHAT IT DOES
  1. Read-only preflight on both arms (aborts if either is unreachable).
  2. COLLISION-MODEL PRE-CHECK (read-only): from the same collision spheres the
     dual CBF uses, report the current inter-arm clearance + each arm's table
     margin, and warn if anything is already in violation. NOTE: enable does
     not MOVE the arms, so there is no motion to filter here - this is a safety
     sanity check on the pose you are about to power, nothing more. The actual
     collision-FILTERED motion lives in dual_home / run_dual_filtered.
  3. ONE gated confirmation, then reset+enable BOTH arms (they briefly depower
     and SAG together - support both), with the firmware-1.6 streamed-enable
     recovery applied per arm if reset_arm times out.
  4. Both arms hold in place; the process exits (see the H8 watchdog note).

The right arm loads with zed_mirrored=True (its camera bracket is mounted 180
opposite the left's) so the clearance numbers reflect the real hardware.
"""

from __future__ import annotations

import argparse

import numpy as np
import jax.numpy as jnp

from oscbf.core.manipulator import load_piper
from oscbf.dual_arm.dual_env import make_dual_env, N_DOF
from oscbf.robot_ops.preflight import run_preflight
from oscbf.robot_ops.safety import check_health
from oscbf.robot_ops.telemetry import TelemetryTimeout
from oscbf.dual_arm.can_ports import (
    CAN_HELP_LEFT, CAN_HELP_RIGHT, apply_to_args,
)

BASE_SEP = 0.32
TABLE_Z = 0.0
TABLE_MARGIN = 0.05
INTER_ARM_MARGIN = 0.03


def collision_report(left, right, qL, qR, offset_left, offset_right) -> bool:
    """READ-ONLY: print inter-arm + table clearance at the current pose from the
    collision-sphere model. Returns True if everything clears, False if any
    barrier is already violated."""
    bL = np.asarray(offset_left)
    bR = np.asarray(offset_right)
    colL = np.asarray(left.link_collision_data(jnp.asarray(qL)))
    colR = np.asarray(right.link_collision_data(jnp.asarray(qR)))

    # inter-arm: every left sphere vs every right sphere (world frame)
    pL = colL[:, :3] + bL
    pR = colR[:, :3] + bR
    d_inter = (np.linalg.norm(pL[:, None, :] - pR[None, :, :], axis=-1)
               - (colL[:, 3, None] + colR[None, :, 3]))
    min_inter = float(d_inter.min()) - INTER_ARM_MARGIN

    # per-arm table clearance (offsets are y-only so world z == local z)
    table = TABLE_Z + TABLE_MARGIN
    min_table_L = float((colL[:, 2] - colL[:, 3] - table).min())
    min_table_R = float((colR[:, 2] - colR[:, 3] - table).min())

    print("[dual_enable] collision-model pre-check (read-only, current pose):")
    print(f"    inter-arm clearance : {min_inter:+.3f} m")
    print(f"    LEFT  table margin  : {min_table_L:+.3f} m")
    print(f"    RIGHT table margin  : {min_table_R:+.3f} m")

    ok = True
    if min_inter < 0:
        print("    !! WARNING: arms are INTERSECTING at the current pose. "
              "Separate them by hand (disabled) before enabling.")
        ok = False
    if min_table_L < 0 or min_table_R < 0:
        print("    !! WARNING: an arm is BELOW the table plane at the current pose.")
        ok = False
    return ok


def dual_gated_enable(env, auto_yes: bool = False) -> bool:
    """One confirmation, then reset+enable BOTH arms, with per-arm firmware-1.6
    streamed-enable recovery. Returns True if both ended up enabled."""
    import time
    from oscbf.robot_ops.safety import _streamed_enable_recovery

    if env.is_ready():
        print("[dual_enable] both arms already enabled + CAN_COMMAND: enabling "
              "is a no-op (NO reset, NO drop).")
        env.enable()
        return True

    q = np.round(np.asarray(env.get_joint_state(), float), 4)
    print("\n" + "#" * 64)
    print("# BOTH ARMS ARE NOT ENABLED. Enabling will RESET them:")
    print("#   both arms briefly DEPOWER and will SAG/DROP under gravity.")
    print("#   Put BOTH in a safe, compact, SUPPORTED pose NOW.")
    print(f"#   current q = {q.tolist()}")
    print("#" * 64)

    if auto_yes:
        print("!! auto_yes: RESET + ENABLE both in 3 seconds (Ctrl-C aborts) !!")
        try:
            for i in (3, 2, 1):
                print(f"!!   {i} ...")
                time.sleep(1.0)
        except KeyboardInterrupt:
            print("[dual_enable] aborted during countdown; arms untouched.")
            return False
    else:
        try:
            answer = input("Type 'yes' to RESET + enable BOTH (anything else aborts): ")
        except (KeyboardInterrupt, EOFError):
            print("\n[dual_enable] aborted; arms untouched (not enabled).")
            return False
        if answer.strip().lower() != "yes":
            print("[dual_enable] not confirmed; arms untouched (not enabled).")
            return False

    # Enable each arm; recover per-arm on the firmware-1.6 reset_arm timeout.
    for label, sub in (("LEFT", env.left), ("RIGHT", env.right)):
        try:
            sub.enable()
        except TimeoutError:
            print(f"[dual_enable] {label}: reset_arm timed out (ctrl_mode stuck "
                  "in STANDBY?); trying streamed enable recovery...")
            if not _streamed_enable_recovery(sub):
                print(f"[dual_enable] {label}: streamed enable also failed. Press "
                      "the PHYSICAL mode button on that arm's base, then rerun.")
                return False
            print(f"[dual_enable] {label}: streamed enable succeeded.")
    env._enabled = env.left._enabled and env.right._enabled
    return True


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--can-left", default=None, help=CAN_HELP_LEFT)
    ap.add_argument("--can-right", default=None, help=CAN_HELP_RIGHT)
    ap.add_argument("--base-sep", type=float, default=BASE_SEP,
                    help="center-to-center base separation [m] for the clearance check")
    ap.add_argument("--yes", action="store_true",
                    help="scripted use: skip the confirmation (loud banner + 3 s countdown)")
    args = ap.parse_args()
    apply_to_args(args)

    print(f"[dual_enable] LEFT={args.can_left}  RIGHT={args.can_right}")
    for label, port in (("LEFT", args.can_left), ("RIGHT", args.can_right)):
        report = run_preflight(port)
        print(f"  {label} ({port}): {report.summary()}")
        if not report.ok:
            print(f"[dual_enable] preflight FAILED on {label} ({port}); aborting.")
            return 1

    offset_left = (0.0, +args.base_sep / 2.0, 0.0)
    offset_right = (0.0, -args.base_sep / 2.0, 0.0)

    env = make_dual_env("real", can_port_left=args.can_left,
                        can_port_right=args.can_right)
    q = np.asarray(env.get_joint_state(), float)

    # collision-model pre-check (right arm bracket mirrored - see module docstring)
    left = load_piper(with_collision=True)
    right = load_piper(with_collision=True, zed_mirrored=True)
    collision_report(left, right, q[:N_DOF], q[N_DOF:], offset_left, offset_right)

    if not dual_gated_enable(env, auto_yes=args.yes):
        return 1
    try:
        env.hold()
    except TelemetryTimeout as exc:
        print("[dual_enable] REFUSED to issue a hold command: telemetry is "
              "not complete and settled after reset.")
        print(f"[dual_enable] {exc}")
        print("[dual_enable] Keep both arms supported; do not run a motion "
              "program until joint telemetry recovers.")
        return 1

    print("\n[dual_enable] both arms enabled and holding.")
    for p in [f"LEFT: {s}" for s in check_health(env.left)] + \
             [f"RIGHT: {s}" for s in check_health(env.right)]:
        print(f"[dual_enable] health: {p}")
    print("[dual_enable] NOTE: if the firmware watchdog disables an arm after "
          "this process exits (H8), just run dual_enable again.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
