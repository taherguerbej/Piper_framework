#!/usr/bin/env python
"""ONE command: closed loop on the real arms + a parallel sim twin, then the
comparison figure.

    # full ladder rung by rung (recommended — closed loop has never run
    # post-j6-fix on hardware):
    python tools/run_parallel_compare.py --mode dry
    python tools/run_parallel_compare.py --mode hold
    python tools/run_parallel_compare.py --mode live

What happens on --mode live:
  1. `dual_policy_deploy --backend real --shadow-sim` runs the policy closed-loop
     on the REAL arms through every existing gate (gated_enable, SafeSession,
     stall abort, 90%-envelope refusal). In the same 100 Hz tick, a PyBullet twin
     seeded at the real start pose receives the IDENTICAL qdot_safe. A GUI window
     shows the twin live next to the real robot.
  2. Two logs come out in the shared schema: <prefix>.npz (real) and
     <prefix>_shadow.npz (twin).
  3. `compare_runs.py` overlays them: per-joint q vs envelope, actions, EE
     distance, sat/barrier, limiting group.

Because both plants get the same commands, real-vs-twin divergence is PURE PLANT
(actuator lag, CAN latency, velocity tracking) — the policy cannot compound its
own reactions differently in the two traces. This is the discriminating
experiment for "is the hardware divergence a plant effect or the policy?".

An abort (stall gate) still saves both logs — the abort trace is the data.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PY = sys.executable


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target-pos", type=float, nargs=3,
                    default=[0.325, -0.175, 0.35])
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--qdot-max", type=float, default=0.15)
    ap.add_argument("--mode", default="dry", choices=["dry", "hold", "live"],
                    help="reality ladder rung (default dry — run it first)")
    ap.add_argument("--prefix", default="par",
                    help="-> <prefix>.npz, <prefix>_shadow.npz, <prefix>_compare.png")
    ap.add_argument("--no-gui", action="store_true",
                    help="suppress the live twin window")
    ap.add_argument("--yes", action="store_true",
                    help="skip deploy's gated_enable prompt (scripted use)")
    args = ap.parse_args()

    real_log = f"{args.prefix}.npz"
    shadow_log = f"{args.prefix}_shadow.npz"
    png = f"{args.prefix}_compare.png"

    cmd = [PY, "-m", "oscbf.dual_arm.dual_policy_deploy",
           "--backend", "real", "--mode", args.mode,
           "--target-pos", *[str(v) for v in args.target_pos],
           "--duration", str(args.duration),
           "--qdot-max", str(args.qdot_max),
           "--shadow-sim", "--log", real_log]
    if args.no_gui:
        cmd.append("--no-gui")
    if args.yes:
        cmd.append("--yes")

    print(f"[parallel] $ {' '.join(cmd)}")
    # Popen + explicit wait, NOT subprocess.call: on Ctrl-C both processes get
    # SIGINT. The child holds the arms and saves its logs; this parent must
    # WAIT for that to finish and then still run the comparison — the first
    # live attempt (2026-07-27) died here with a KeyboardInterrupt traceback
    # and orphaned the whole experiment.
    p = subprocess.Popen(cmd, cwd=REPO)
    try:
        rc = p.wait()
    except KeyboardInterrupt:
        print("\n[parallel] Ctrl-C — waiting for deploy to hold the arms "
              "and save its logs...")
        rc = p.wait()
    if rc != 0:
        print(f"[parallel] deploy exited {rc} "
              "(abort gate / enable refused / envelope refusal). "
              "Logs, if any, are still compared below.")

    if not (REPO / real_log).exists() or not (REPO / shadow_log).exists():
        print("[parallel] missing log(s) — nothing to compare "
              f"(need {real_log} and {shadow_log}).")
        return rc or 1

    subprocess.call([PY, str(REPO / "tools" / "compare_runs.py"),
                     "--a", real_log, "--b", shadow_log, "--save", png],
                    cwd=REPO)
    print(f"\n[parallel] figure: {png}")
    print("[parallel] READ IT AS: A(blue)=real arms, B(red)=sim twin, "
          "same commands.\n"
          "  traces overlap        -> plant is faithful; the divergence you saw\n"
          "                           is the policy itself (matches the sim\n"
          "                           finding: q_des outside the envelope).\n"
          "  real lags/undershoots -> actuator dynamics the twin lacks;\n"
          "                           the velocity-obs channel is then suspect.\n"
          "  divergence grows      -> compounding plant mismatch; closed loop\n"
          "                           needs hardware-in-loop tuning, not sim.")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
