"""READ-ONLY dual-arm joint-offset probe: figure out the right-vs-left j6
(or any joint) encoder offset AND handedness from shared physical references.

WHY: at the same physical wrist orientation the two arms report different j6
encoder values (right ~in-range, left out-of-range / "180deg flipped"). One
pose can't separate a pure zero-offset from a mirror-handed (sign-flipped)
joint, so this captures the SAME physical reference on both arms at TWO
extremes - the mechanical hard stops - which pins down offset and sign.

HOW IT WORKS (nothing is enabled, nothing moves - you position by hand in
TEACH_MODE / limp):
  1. Move BOTH arms' chosen joint to the SAME physical extreme (e.g. the
     POSITIVE hard stop). Press Enter - it averages a few reads per arm.
  2. Move BOTH to the OTHER extreme (NEGATIVE hard stop). Press Enter.
  3. It prints each arm's span, the handedness (same vs mirrored), the
     zero-offset at each reference, a consistency check, and the formula to
     convert a LEFT joint value into RIGHT-arm encoder terms.

Because a hard stop is the same wrist orientation relative to the forearm on
both (identical) arms, the encoder difference there is the pure calibration
offset - independent of where each arm's zero happens to sit.

    conda activate oscbf
    python -m oscbf.dual_arm.j6_offset_probe                 # j6, both stops
    python -m oscbf.dual_arm.j6_offset_probe --joint 6

Stop the live mirror first - only one process can hold can0/can1 at a time.
If the left arm shows a motor error on this joint, clear it and move the
joint back inside range before probing (a faulted joint's readout is junk).
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from piper_control import piper_connect
from oscbf.dual_arm.dual_env import DualPiperRealEnv, N_DOF
from oscbf.dual_arm.can_ports import (
    CAN_HELP_LEFT, CAN_HELP_RIGHT, apply_to_args,
)


def _avg_read(env, n: int = 10, dt: float = 0.02) -> np.ndarray:
    """Average n joint-state reads (12,) to smooth encoder jitter."""
    acc = np.zeros(2 * N_DOF)
    for _ in range(n):
        acc += np.asarray(env.get_joint_state(), float)
        time.sleep(dt)
    return acc / n


def _capture(env, label: str, joint_idx: int) -> tuple[float, float, np.ndarray, np.ndarray]:
    input(f"\n>>> {label}\n    Move BOTH arms' j{joint_idx + 1} to this SAME "
          f"physical position by hand, then press Enter to capture... ")
    q = _avg_read(env)
    qL, qR = q[:N_DOF], q[N_DOF:]
    print(f"    LEFT  q = {np.round(qL, 4).tolist()}")
    print(f"    RIGHT q = {np.round(qR, 4).tolist()}")
    print(f"    -> j{joint_idx + 1}: LEFT={qL[joint_idx]:+.4f}  RIGHT={qR[joint_idx]:+.4f} rad")
    return float(qL[joint_idx]), float(qR[joint_idx]), qL, qR


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--joint", type=int, default=6, choices=[1, 2, 3, 4, 5, 6],
                    help="1-indexed joint to probe (default 6 = wrist roll)")
    ap.add_argument("--can-left", default=None, help=CAN_HELP_LEFT)
    ap.add_argument("--can-right", default=None, help=CAN_HELP_RIGHT)
    args = ap.parse_args()
    apply_to_args(args)
    j = args.joint - 1

    ports = piper_connect.find_ports()
    piper_connect.activate(ports)
    if not piper_connect.active_ports():
        raise SystemExit("No active CAN ports. Are both Pipers connected/powered?")

    print("=" * 64)
    print(f"j{args.joint} OFFSET PROBE - READ-ONLY (no enable, no motion).")
    print("Arms should be limp / TEACH_MODE so you can hand-position them.")
    print("=" * 64)
    env = DualPiperRealEnv(can_port_left=args.can_left,
                           can_port_right=args.can_right, verbose=False)

    # Two shared physical references. Hard stops are the cleanest: identical
    # wrist orientation relative to the forearm on both arms.
    Lp, Rp, _, _ = _capture(env, "REFERENCE 1: POSITIVE (+) hard stop", j)
    Ln, Rn, _, _ = _capture(env, "REFERENCE 2: NEGATIVE (-) hard stop", j)

    left_span = Lp - Ln
    right_span = Rp - Rn
    mirrored = (left_span * right_span) < 0

    print("\n" + "=" * 64)
    print("ANALYSIS")
    print("=" * 64)
    print(f"  LEFT  j{args.joint}:  +stop={Lp:+.4f}  -stop={Ln:+.4f}  span={left_span:+.4f} rad")
    print(f"  RIGHT j{args.joint}:  +stop={Rp:+.4f}  -stop={Rn:+.4f}  span={right_span:+.4f} rad")
    print(f"  |span| LEFT={abs(left_span):.4f}  RIGHT={abs(right_span):.4f} rad "
          f"(should be ~equal if both traveled stop-to-stop)")

    if mirrored:
        # Same physical dir gives opposite encoder dir: right = -left + offset.
        off_p = Rp + Lp
        off_n = Rn + Ln
        print(f"\n  HANDEDNESS: MIRRORED (encoders count opposite directions).")
        print(f"  Model: right = -left + offset")
        print(f"    offset at +stop = right + left = {off_p:+.4f}")
        print(f"    offset at -stop = right + left = {off_n:+.4f}")
        offset = 0.5 * (off_p + off_n)
        spread = abs(off_p - off_n)
        print(f"    mean offset = {offset:+.4f} rad  (consistency spread {spread:.4f})")
        print(f"\n  => convert a LEFT j{args.joint} value to RIGHT encoder terms:")
        print(f"       right = -left + ({offset:+.4f})")
    else:
        # Same handedness: pure zero offset, right = left + offset.
        off_p = Rp - Lp
        off_n = Rn - Ln
        print(f"\n  HANDEDNESS: SAME (both count the same direction).")
        print(f"  Model: right = left + offset")
        print(f"    offset at +stop = right - left = {off_p:+.4f}")
        print(f"    offset at -stop = right - left = {off_n:+.4f}")
        offset = 0.5 * (off_p + off_n)
        spread = abs(off_p - off_n)
        print(f"    mean offset = {offset:+.4f} rad  (consistency spread {spread:.4f})")
        print(f"    = {np.degrees(offset):+.1f} deg")
        print(f"\n  => convert a LEFT j{args.joint} value to RIGHT encoder terms:")
        print(f"       right = left + ({offset:+.4f})")

    print(f"\n  Consistency spread should be small (< ~0.05 rad). If it is large,")
    print(f"  the two captures were not at the SAME physical orientation, or a")
    print(f"  joint was faulted/out-of-range - re-run after clearing errors.")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
