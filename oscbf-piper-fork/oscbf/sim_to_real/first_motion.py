"""FIRST MOTION test - the key milestone before any closed loop.

Ramps ONE joint by a tiny amount over several slow steps, timing each
read+command cycle to measure the TRUE write/loop latency (the last number we
couldn't get without motion). Confirms the arm moves as commanded, then holds.

PREREQUISITES:
  - Run startup.py first (CAN up, arm reset+enabled), OR let this script's
    conditional enable() handle it (it will reset+drop only if not ready).
  - E-STOP within reach. Be ready to: hit hardware e-stop, or in another
    terminal run `sudo ip link set can0 down` to kill comms.
  - Workspace clear; arm able to move the tiny commanded amount safely.

Run:
    python -m oscbf.sim_to_real.first_motion

SAFETY: tiny delta (default 0.05 rad on one joint), slow (qdot_max in the env),
prompts before moving, holds position on exit (never powers off / drops).
"""

from __future__ import annotations

import time
import argparse
import numpy as np

from piper_control import piper_connect
from oscbf.sim_to_real.piper_real_env import PiperRealEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joint", type=int, default=0,
                    help="which joint to nudge (0-5). default 0.")
    ap.add_argument("--delta", type=float, default=0.05,
                    help="total joint move in radians. default 0.05 (~2.9 deg).")
    ap.add_argument("--steps", type=int, default=50,
                    help="number of small increments. default 50.")
    ap.add_argument("--dt", type=float, default=0.01,
                    help="seconds per step. default 0.01 (100 Hz).")
    args = ap.parse_args()

    assert 0 <= args.joint <= 5, "joint must be 0-5"
    assert abs(args.delta) <= 0.3, "refusing delta > 0.3 rad for a first test"

    print("=" * 64)
    print("FIRST MOTION test")
    print(f"  joint {args.joint}  delta {args.delta:+.3f} rad  "
          f"over {args.steps} steps @ {1/args.dt:.0f} Hz")
    print("=" * 64)

    # CAN up (idempotent)
    ports = piper_connect.find_ports()
    piper_connect.activate(ports)
    if not piper_connect.active_ports():
        raise SystemExit("No active CAN ports. Is the Piper connected/powered?")

    env = PiperRealEnv(can_port="can0", qdot_max=0.3, dt=args.dt, verbose=True)

    # Conditional enable: skips reset (no drop) if already enabled.
    if not env.is_ready():
        print("\nArm not ready -> enable() will RESET (brief drop/sag).")
        print("Make sure the arm is in a safe pose.")
    env.enable()

    q0 = env.get_joint_state()
    print(f"\ncurrent q = {np.round(q0, 4)}")
    q_target = q0.copy()
    q_target[args.joint] += args.delta
    print(f"target  q = {np.round(q_target, 4)}  "
          f"(joint {args.joint}: {q0[args.joint]:+.4f} -> {q_target[args.joint]:+.4f})")

    # Confirm joint limit isn't violated by the target
    if not (env.q_min[args.joint] <= q_target[args.joint] <= env.q_max[args.joint]):
        raise SystemExit(
            f"target exceeds joint {args.joint} limit "
            f"[{env.q_min[args.joint]:.3f}, {env.q_max[args.joint]:.3f}]; "
            f"pick a smaller/opposite delta."
        )

    try:
        input("\n*** The arm WILL move a little. Press Enter to proceed "
              "(Ctrl-C aborts)... ")
    except KeyboardInterrupt:
        print("\naborted before motion; holding.")
        env.hold()
        return

    # Ramp: linear interpolation from q0 to q_target over `steps`,
    # commanding absolute positions, timing each read+command cycle.
    loop_dts = []
    try:
        for i in range(1, args.steps + 1):
            t0 = time.perf_counter()
            alpha = i / args.steps
            q_cmd = (1 - alpha) * q0 + alpha * q_target
            # clamp as a backstop, then command absolute position
            q_cmd = np.clip(q_cmd, env.q_min, env.q_max)
            env.robot.command_joint_positions(q_cmd.tolist())
            # read back (cached, microseconds)
            q_now = env.get_joint_state()
            loop_ms = (time.perf_counter() - t0) * 1e3
            loop_dts.append(loop_ms)
            if i % 10 == 0 or i == args.steps:
                err = q_now[args.joint] - q_cmd[args.joint]
                print(f"  step {i:3d}/{args.steps}  "
                      f"cmd_j{args.joint}={q_cmd[args.joint]:+.4f}  "
                      f"meas={q_now[args.joint]:+.4f}  "
                      f"err={err:+.4f}  loop={loop_ms:.2f} ms")
            # pace to target dt
            elapsed = time.perf_counter() - t0
            if elapsed < args.dt:
                time.sleep(args.dt - elapsed)
    except KeyboardInterrupt:
        print("\ninterrupted mid-motion - holding.")
    finally:
        env.hold()

    q_final = env.get_joint_state()
    moved = q_final[args.joint] - q0[args.joint]
    loop_dts = np.asarray(loop_dts) if loop_dts else np.array([0.0])

    print("\n=== result ===")
    print(f"  joint {args.joint}: moved {moved:+.4f} rad "
          f"(commanded {args.delta:+.4f})")
    print(f"  tracking error at end: {q_final[args.joint]-q_target[args.joint]:+.4f} rad")
    print(f"  loop timing (read+command+pace): "
          f"median {np.median(loop_dts):.2f} ms, max {loop_dts.max():.2f} ms")
    print(f"  => achieved ~{1000/np.median(loop_dts):.0f} Hz "
          f"(this INCLUDES the real command write latency)")
    print("\nArm is holding. Use env.power_off() ONLY if supported (it drops).")


if __name__ == "__main__":
    main()
