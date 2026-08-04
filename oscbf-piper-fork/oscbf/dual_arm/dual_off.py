"""Dual-arm OFF: park BOTH Pipers to the compact rest pose, then POWER OFF both.

The dual analogue of `python -m oscbf.robot_ops off --can-port canX`, for the
whole rig in one process. The ONLY sanctioned dual depower path: both arms
ease to a compact, low rest pose FIRST (so they relax onto their rest instead
of dropping from wherever they happened to be), then power off together.

    python -m oscbf.dual_arm.dual_off
    python -m oscbf.dual_arm.dual_off --can-left can0 --can-right can1  # if ports swapped

Sequence:
  1. Read-only preflight on both arms.
  2. ONE gated confirmation, then reset+enable both (per-arm fw-1.6 recovery).
  3. ONE "Enter to proceed" gate, then filtered move of BOTH arms to the
     compact rest pose under the relaxed homing filter (limits+table x2 +
     inter-arm) — same 12-DOF QP as dual_home.
  4. Loud POWER OFF banner, one 'yes' confirmation, then power off BOTH.
     *** BOTH arms depower and settle under gravity — make sure both are
     supported / safe to relax. ***

Ctrl-C at any point before the final 'yes' holds both arms (powered), never a
drop (SafeSession). The right arm loads zed_mirrored=True so the inter-arm
clearance during parking reflects the real bracket.
"""

from __future__ import annotations

import argparse

import numpy as np
import jax.numpy as jnp
from cbfpy import CBF

from oscbf.core.manipulator import load_piper
from oscbf.dual_arm.dual_env import make_dual_env, N_DOF
from oscbf.dual_arm.dual_home import DualHomingConfig, dual_go_home
from oscbf.dual_arm.dual_enable import dual_gated_enable
from oscbf.robot_ops import config
from oscbf.robot_ops.homing import REST_POSE_COMPACT
from oscbf.robot_ops.preflight import run_preflight
from oscbf.robot_ops.safety import SafeSession
from oscbf.dual_arm.can_ports import (
    CAN_HELP_LEFT, CAN_HELP_RIGHT, apply_to_args,
)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--can-left", default=None, help=CAN_HELP_LEFT)
    ap.add_argument("--can-right", default=None, help=CAN_HELP_RIGHT)
    ap.add_argument("--base-sep", type=float, default=0.32,
                    help="center-to-center base separation [m]")
    ap.add_argument("--dt", type=float, default=config.SMOOTH_DT)
    ap.add_argument("--qdot_max", type=float, default=0.2,
                    help="rad/s, all 12 joints (matches robot_ops off default)")
    ap.add_argument("--alpha_gain", type=float, default=10.0)
    ap.add_argument("--lower-j2", type=float, default=0.0, metavar="RAD",
                    help="subtract this from j2 in the park pose. NOTE j2's "
                         "limit is [0, 3.14] and the rest pose is already at "
                         "~0, so a positive value here targets a pose behind "
                         "the joint stop: j2 will not move and the ease will "
                         "sit at that error until the step cap. Warned at "
                         "startup, not blocked.")
    ap.add_argument("--rest-pose", type=float, nargs=6, default=None,
                    metavar=("J1", "J2", "J3", "J4", "J5", "J6"),
                    help="full 6-joint park pose override, applied to BOTH "
                         "arms (default: the measured REST_POSE_COMPACT). "
                         "Clearance is previewed and refused if below the "
                         "table barrier.")
    ap.add_argument("--table-margin", type=float, default=0.05, metavar="M",
                    help="table barrier standoff [m], default 0.05. This is "
                         "the guard that stops the arms contacting the bench. "
                         "LOWERING IT TRADES REAL SAFETY MARGIN for park "
                         "height — the arms also SAG when depowered, so the "
                         "final resting height is lower than the parked one. "
                         "Do not go below ~0.02 without watching the descent.")
    ap.add_argument("--yes", action="store_true",
                    help="scripted use: skip the gated_enable prompt")
    args = ap.parse_args()
    apply_to_args(args)

    print(f"[dual_off] preflight: LEFT={args.can_left}  RIGHT={args.can_right}")
    for label, port in (("LEFT", args.can_left), ("RIGHT", args.can_right)):
        report = run_preflight(port)
        print(f"  {label} ({port}): {report.summary()}")
        if not report.ok:
            print(f"[dual_off] preflight FAILED on {label} ({port}); aborting.")
            return 1

    offset_left = (0.0, +args.base_sep / 2.0, 0.0)
    offset_right = (0.0, -args.base_sep / 2.0, 0.0)

    print("[dual_off] building relaxed dual parking filter "
          "(limits+table x2 + inter-arm), JIT...")
    left = load_piper(with_collision=True)
    # Right arm's camera bracket is bolted 180° opposite the left's.
    right = load_piper(with_collision=True, zed_mirrored=True)
    cfg = DualHomingConfig(left, right, offset_left, offset_right,
                           qdot_max=args.qdot_max, alpha_gain=args.alpha_gain,
                           table_margin=args.table_margin)
    cbf = CBF.from_config(cfg)

    rest_pose = (np.asarray(args.rest_pose, float) if args.rest_pose
                 else REST_POSE_COMPACT.copy())
    if args.lower_j2:
        # Operator-requested form: subtract from j2 directly.
        rest_pose = rest_pose.copy()
        rest_pose[1] -= args.lower_j2

    # (1) JOINT-LIMIT feasibility — WARN ONLY, does not block.
    # j2's range is [0, 3.14] and REST_POSE_COMPACT already sits at -0.0224,
    # so any --lower-j2 target is behind the joint's hard stop. Measured
    # 2026-07-27: --lower-j2 0.20 left both arms pinned at j2=0 with max_err
    # frozen at 0.222 rad and qdot_safe ~0.001 for 3100 steps, then had to be
    # Ctrl-C'd. The run is not dangerous — the joint-limit barrier simply
    # refuses — but nothing moves on that joint. Printed loudly so the stall
    # is expected rather than mysterious.
    jlo = np.asarray(left.joint_lower_limits)
    jhi = np.asarray(left.joint_upper_limits)
    bad = [(j, float(rest_pose[j])) for j in range(6)
           if not (jlo[j] <= rest_pose[j] <= jhi[j])]
    for j, v in bad:
        print(f"[dual_off] WARNING: j{j+1} target {v:+.4f} is OUTSIDE its limit "
              f"[{jlo[j]:+.4f}, {jhi[j]:+.4f}] — that joint will NOT move; "
              f"expect max_err to sit at ~{abs(v - float(np.clip(v, jlo[j], jhi[j]))):.3f} rad.")

    # (2) TABLE clearance, previewed before anything moves.
    dense = np.asarray(left.link_collision_data(jnp.asarray(rest_pose)))
    clearance = float((dense[:, 2] - dense[:, 3]).min())
    barrier_z = args.table_margin
    print(f"[dual_off] park pose      : {np.round(rest_pose, 4).tolist()}")
    print(f"[dual_off] lowest sphere  : {clearance*100:.2f} cm above the table")
    print(f"[dual_off] table barrier  : blocks below {barrier_z*100:.2f} cm "
          f"-> headroom {(clearance - barrier_z)*100:+.2f} cm")
    if clearance <= barrier_z:
        print(f"[dual_off] REFUSING: this pose is BELOW the table barrier — the "
              f"filter would stall part-way and never reach it.\n"
              f"[dual_off] Either raise the pose, or lower --table-margin "
              f"(currently {args.table_margin}) — but see the warning in --help.")
        return 1
    if clearance - barrier_z < 0.005:
        print("[dual_off] NOTE: under 0.5 cm of headroom; expect the filter to "
              "slow the last part of the descent.")

    rest = np.concatenate([rest_pose, rest_pose])
    _ = np.asarray(cbf.safety_filter(jnp.asarray(rest), jnp.zeros(2 * N_DOF)))  # warmup

    env = make_dual_env("real", can_port_left=args.can_left,
                        can_port_right=args.can_right, dt=args.dt,
                        qdot_max=args.qdot_max)

    with SafeSession(env):
        if not dual_gated_enable(env, auto_yes=args.yes):
            print("[dual_off] arms not enabled; nothing to park. If they are "
                  "already limp, they are already 'off'.")
            return 1
        try:
            input("\n*** BOTH arms will MOVE to the compact rest pose. Enter to "
                  "proceed (Ctrl-C aborts, holds)... ")
        except (KeyboardInterrupt, EOFError):
            print("\n[dual_off] aborted; holding.")
            return 1

        dual_go_home(env, cbf, dt=args.dt, qdot_max=args.qdot_max,
                     home=rest, mode="live", tol=0.05)

    # Outside SafeSession: an explicit, separately-confirmed depower.
    print("\n" + "#" * 64)
    print("# POWER OFF: BOTH arms will depower and settle under gravity from")
    print("# the rest pose. Make sure BOTH are acceptable / supported.")
    print("#" * 64)
    try:
        answer = input("Type 'yes' to POWER OFF BOTH (anything else keeps holding): ")
    except (KeyboardInterrupt, EOFError):
        answer = ""
    if answer.strip().lower() != "yes":
        print("[dual_off] not confirmed; both arms keep holding (still powered).")
        env.hold()
        return 1
    env.power_off()
    print("[dual_off] both arms powered off.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
