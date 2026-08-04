"""Report how much of a recorded trajectory sits ON the CBF joint envelope.

WHY (2026-08-04): a replay of `traj_v5.npz` looked healthy by every headline
number — track_err converged to 0.001 rad, worst 0.053 rad, "a good replay" by
the tool's own criterion — while the end effector visibly oscillated. The cause
was not in the replay. The RECORDING ends with five joints parked 0.004 rad from
the 90% joint envelope:

    LEFT  margin: [1.925  0.004  0.004  0.179  0.004  0.004]
    RIGHT margin: [2.215  1.400  1.235  0.481  0.004  1.182]

0.004 rad is the barrier's equilibrium standoff, where alpha*h balances the
commanded velocity. The unclipped policy drives those joints out during
recording, the CBF clamps them, and the clamped pose is what gets saved. On
replay the QP then arbitrates between several simultaneously-active constraints
every tick and the solution jitters — visible at the end effector, invisible in
track_err, because the arm is faithfully tracking a reference that is itself
pinned.

    traj_v3.npz   441/1000 steps pinned (44.1%), from step 0
    traj_v5.npz   800/1029 steps pinned (77.7%), from step 229

Run this BEFORE trusting a recording. It reuses the deployment's own limit
model — `load_piper`, `ops_config.arm_joint_limits` (so the LEFT j6 +1.30 clamp
applies), and `JOINT_LIMIT_FACTOR` — so it cannot drift from what replay
enforces.

    python tools/check_traj_margin.py traj_v5.npz
    python tools/check_traj_margin.py traj_*.npz --min-margin 0.05

Exit status is 1 if any trajectory fails, so it can gate a record step.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from oscbf.core.manipulator import load_piper
from oscbf.robot_ops import config as ops_config
from oscbf.dual_arm.dual_policy_record_replay import JOINT_LIMIT_FACTOR

N_DOF = 6

# A joint this close to the barrier is effectively ON it: the CBF is doing the
# holding, not the reference. Chosen from the observed 0.004 rad standoff.
PINNED_RAD = 0.01
# Default acceptance: no joint should come nearer than this at any point.
DEFAULT_MIN_MARGIN = 0.05


def envelope(robot, arm: str, factor: float = JOINT_LIMIT_FACTOR):
    """The (lo, hi) box the CBF's joint-limit barrier actually enforces.

    Mirrors DualPiperFullConfig._single_arm_h: overrides first, then shrink
    about the midpoint by `factor`.
    """
    lim = ops_config.arm_joint_limits(robot, arm)
    if lim is None:
        lo = np.asarray(robot.joint_lower_limits, dtype=float)
        hi = np.asarray(robot.joint_upper_limits, dtype=float)
    else:
        lo, hi = np.asarray(lim[0], float), np.asarray(lim[1], float)
    mid = 0.5 * (hi + lo)
    half = 0.5 * (hi - lo) * factor
    return mid - half, mid + half


def margins(q: np.ndarray, envL, envR) -> np.ndarray:
    """(steps, 12) distance from each joint to its nearer envelope wall."""
    mL = np.minimum(q[:, :N_DOF] - envL[0], envL[1] - q[:, :N_DOF])
    mR = np.minimum(q[:, N_DOF:] - envR[0], envR[1] - q[:, N_DOF:])
    return np.concatenate([mL, mR], axis=1)


def report(path: str, envL, envR, min_margin: float) -> bool:
    d = np.load(path, allow_pickle=True)
    if "q_ref" not in d:
        print(f"{path}: no 'q_ref' — not a recorded trajectory, skipping")
        return True
    q = np.asarray(d["q_ref"], dtype=float)
    m = margins(q, envL, envR)
    per_step = m.min(axis=1)
    pinned = per_step < PINNED_RAD
    worst_j = int(np.unravel_index(np.argmin(m), m.shape)[1])
    side = "LEFT" if worst_j < N_DOF else "RIGHT"

    ok = per_step.min() >= min_margin
    print(f"\n=== {path} ===")
    rec = d["recorded_at"] if "recorded_at" in d else "?"
    tgt = d["target_pos"] if "target_pos" in d else "?"
    print(f"  recorded {rec}   target {tgt}   {len(q)} steps")
    print(f"  worst margin  {per_step.min():+.4f} rad  "
          f"({side} j{worst_j % N_DOF + 1})")
    print(f"  pinned (<{PINNED_RAD} rad): {int(pinned.sum())}/{len(q)} "
          f"({100 * pinned.mean():.1f}%)"
          + (f", first at step {int(np.argmax(pinned))}" if pinned.any() else ""))
    print(f"  final-pose margin per joint:")
    print(f"    LEFT  {np.round(m[-1, :N_DOF], 3)}")
    print(f"    RIGHT {np.round(m[-1, N_DOF:], 3)}")
    print(f"  -> {'PASS' if ok else 'FAIL'} (need >= {min_margin} rad)")
    if not ok:
        print("     A pinned recording replays as end-effector oscillation even "
              "when track_err looks clean. Re-record at a less extreme target, "
              "or trim before the first pinned step.")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traj", nargs="+", help="recorded .npz trajectory file(s)")
    ap.add_argument("--min-margin", type=float, default=DEFAULT_MIN_MARGIN,
                    help=f"required clearance [rad] (default {DEFAULT_MIN_MARGIN})")
    args = ap.parse_args()

    left_robot = load_piper(with_collision=True)
    right_robot = load_piper(with_collision=True, zed_mirrored=True)
    envL = envelope(left_robot, "left")
    envR = envelope(right_robot, "right")

    ok = all(report(p, envL, envR, args.min_margin) for p in args.traj)
    print()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
