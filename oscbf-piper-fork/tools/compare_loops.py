#!/usr/bin/env python
"""Run the closed loop in SIM and on the REAL rig from the same start pose,
log both, and plot them together.

The question this exists to answer: open-loop replay tracks cleanly on hardware
(track_err flat ~0.048 rad, 2026-07-27) but closed-loop deploy diverges. Is that
a plant difference (actuator lag, velocity-estimate noise, CAN latency) or is
the policy behaving the same way in both and sim simply never reproduced it?
You cannot tell from two runs taken at different times from different poses —
hence one launcher, one start pose, two plants.

    # read-only rehearsal: sim leg only, nothing moves
    python tools/compare_loops.py --dry-run

    # the real comparison (arms MOVE in the live leg)
    python tools/compare_loops.py --target-pos 0.325 -0.175 0.35 --duration 20

    # add the open-loop replay of a known-good trajectory as a third trace
    python tools/compare_loops.py --replay traj_v3.npz

ORDER OF OPERATIONS, and why:
  1. Read both arms' poses ONCE, read-only (settled read, no enable).
  2. Run the SIM leg seeded at exactly that pose. Nothing moves.
  3. Show the sim result and GATE. If the sim leg already diverges, you have
     your answer without touching hardware — and you should stop.
  4. Only then run the LIVE leg, through the normal gated deploy path.
  5. Plot both.

SAFETY: the live leg drives the arms in CLOSED LOOP, which as of 2026-07-27 has
never been run post-j6-fix (HANDOFF_hardening_2026-07-27.md §6.5). It shells out
to `dual_policy_deploy` so every existing gate applies unchanged — gated_enable,
SafeSession, the stall abort gate, the 90%-envelope refusal. This launcher adds
its own confirmation on top; it does not bypass anything. Run the ladder
(--mode dry, then hold) before letting it go live.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
PY = sys.executable


def _run(cmd: list[str], label: str) -> int:
    print(f"\n{'=' * 70}\n[compare] {label}\n[compare] $ {' '.join(cmd)}\n{'=' * 70}",
          flush=True)
    return subprocess.call(cmd, cwd=REPO)


def deploy_cmd(args, backend: str, mode: str, log: str, q_init: str | None = None):
    cmd = [PY, "-m", "oscbf.dual_arm.dual_policy_deploy",
           "--backend", backend, "--mode", mode,
           "--target-pos", *[str(v) for v in args.target_pos],
           "--duration", str(args.duration),
           "--qdot-max", str(args.qdot_max),
           "--log", log]
    if backend == "sim":
        cmd += ["--q-init", q_init or "real"]
        if args.no_gui:
            cmd.append("--no-gui")
    if args.yes:
        cmd.append("--yes")
    return cmd


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target-pos", type=float, nargs=3,
                    default=[0.325, -0.175, 0.35],
                    help="target in the TRAINING frame (trained box: "
                         "x 0.25-0.40, y -0.30..-0.05, z 0.25-0.45)")
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--qdot-max", type=float, default=0.15)
    ap.add_argument("--prefix", default="cmp",
                    help="output prefix -> <prefix>_sim.npz / _live.npz / .png")
    ap.add_argument("--replay", default=None, metavar="TRAJ.npz",
                    help="also replay this trajectory in sim as an open-loop "
                         "reference trace")
    ap.add_argument("--q-init", default="real",
                    choices=["real", "default", "home", "sim"],
                    help="sim leg start pose (default 'real' = seeded from the "
                         "arms, which is what makes the comparison valid)")
    ap.add_argument("--dry-run", action="store_true",
                    help="sim leg only — nothing touches the arms")
    ap.add_argument("--live-mode", default="live", choices=["dry", "hold", "live"],
                    help="ladder rung for the hardware leg (default live)")
    ap.add_argument("--no-gui", action="store_true")
    ap.add_argument("--yes", action="store_true",
                    help="skip deploy's own enable prompt (NOT this launcher's)")
    args = ap.parse_args()

    sim_log = f"{args.prefix}_sim.npz"
    live_log = f"{args.prefix}_live.npz"
    logs = []

    # ---- 1/2. SIM leg, seeded from the real arms (read-only) --------------
    rc = _run(deploy_cmd(args, "sim", "live", sim_log, args.q_init),
              f"SIM closed loop (q_init={args.q_init}) -> {sim_log}")
    if rc != 0:
        print("[compare] sim leg failed; not proceeding to hardware.")
        return 1
    logs.append(sim_log)

    # ---- optional open-loop reference ------------------------------------
    if args.replay:
        rep_log = f"{args.prefix}_replay.npz"
        rc = _run([PY, "-m", "oscbf.dual_arm.dual_policy_record_replay",
                   "replay", args.replay, "--mode", "sim", "--log", rep_log]
                  + (["--no-gui"] if args.no_gui else []),
                  f"SIM open-loop replay of {args.replay} -> {rep_log}")
        if rc == 0:
            logs.append(rep_log)
        else:
            print("[compare] replay leg failed; continuing without it.")

    # ---- 3. gate ----------------------------------------------------------
    if args.dry_run:
        print("\n[compare] --dry-run: stopping before the hardware leg.")
        _plot(args, logs)
        return 0

    print("\n" + "!" * 70)
    print("!! NEXT LEG DRIVES THE REAL ARMS IN CLOSED LOOP.")
    print("!! Closed-loop deploy has NOT been run since the j6 re-zero.")
    print("!! Review the sim trace above FIRST — if it already diverges, stop.")
    print("!! e-stop in hand. `canoff` in a second terminal kills both arms.")
    print("!" * 70)
    try:
        if input("Type 'run' to proceed with the hardware leg: ").strip() != "run":
            print("[compare] aborted before hardware. Sim log kept.")
            _plot(args, logs)
            return 0
    except (KeyboardInterrupt, EOFError):
        print("\n[compare] aborted before hardware. Sim log kept.")
        _plot(args, logs)
        return 0

    # ---- 4. LIVE leg, through the normal gated deploy path ----------------
    rc = _run(deploy_cmd(args, "real", args.live_mode, live_log),
              f"LIVE closed loop (--mode {args.live_mode}) -> {live_log}")
    if rc == 0:
        logs.append(live_log)
    else:
        print(f"[compare] live leg exited {rc} (abort gate? enable refused?). "
              "Plotting whatever was captured.")
        if Path(REPO / live_log).exists():
            logs.append(live_log)

    _plot(args, logs)
    return 0


def _plot(args, logs: list[str]) -> None:
    logs = [l for l in logs if (REPO / l).exists()]
    if not logs:
        print("[compare] no logs to plot.")
        return
    png = f"{args.prefix}_compare.png"
    _run([PY, str(REPO / "tools" / "plot_deploy_log.py"), *logs, "--save", png],
         f"analysis -> {png}")
    print(f"\n[compare] done. Logs: {', '.join(logs)}")
    print(f"[compare] plot: {png}")
    print("[compare] What to look for:\n"
          "  - sim and live tracking each other  -> the plant is not the cause;\n"
          "    the policy behaves the same way and sim reproduces it.\n"
          "  - live diverging where sim does not -> plant difference (actuator\n"
          "    lag, finite-difference velocity noise in the obs, CAN latency).\n"
          "  - the open-loop replay trace flat while both closed loops wander\n"
          "    -> it is the policy in the loop, not the tracking bridge or CBF.")


if __name__ == "__main__":
    raise SystemExit(main())
