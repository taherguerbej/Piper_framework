"""Smoke test: two Pipers in one PyBullet scene, both moving. No filter, no box.

Just confirms the dual-arm env loads, both arms are controllable through the
12-DOF plug, and the scene looks right. A gentle sinusoid drives each arm so
you can see them move independently.

    python -m oscbf.dual_arm.run_dual_smoketest
    python -m oscbf.dual_arm.run_dual_smoketest --steps 3000
"""

from __future__ import annotations

import argparse
import numpy as np

from oscbf.dual_arm.dual_env import make_dual_env, N_DOF


def gentle_dual_sinusoid(dt=0.01, amp=0.15, qdot_clip=0.3):
    """Independent gentle sinusoidal joint velocities for both arms (12,)."""
    # per-joint frequencies (Hz), arms slightly out of phase
    freq_L = np.array([0.20, 0.15, 0.18, 0.30, 0.25, 0.22])
    freq_R = np.array([0.18, 0.17, 0.20, 0.27, 0.30, 0.20])
    phase_R = np.array([1.0, 1.5, 0.5, 2.0, 1.0, 1.5])
    t = 0.0

    def compute(q):
        nonlocal t
        wL = 2 * np.pi * freq_L
        wR = 2 * np.pi * freq_R
        qdotL = amp * wL * np.cos(wL * t)
        qdotR = amp * wR * np.cos(wR * t + phase_R)
        t += dt
        out = np.concatenate([qdotL, qdotR])
        return np.clip(out, -qdot_clip, qdot_clip)

    return compute


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--qdot_max", type=float, default=0.3)
    args = ap.parse_args()

    print("creating dual-arm env (two Pipers, 30 cm apart)...")
    env = make_dual_env("sim", dt=args.dt, qdot_max=args.qdot_max, gui=True)

    brain = gentle_dual_sinusoid(dt=args.dt, qdot_clip=args.qdot_max)

    print(f"[loop] driving both arms, {args.steps} steps @ {1/args.dt:.0f} Hz")
    import time
    for step in range(args.steps):
        q = env.get_joint_state()            # (12,)
        qdot = brain(q)                      # (12,)
        env.apply_control(qdot)
        env.step()
        if step % 200 == 0:
            qL, qR = q[:N_DOF], q[N_DOF:]
            print(f"  step {step:5d}  qL[:3]={np.round(qL[:3],2)}  "
                  f"qR[:3]={np.round(qR[:3],2)}")
        time.sleep(args.dt)                  # real-time pace so you can watch

    env.hold()
    print("[done] both arms driven cleanly through the 12-DOF plug.")
    qf = env.get_joint_state()
    print(f"  final qL = {np.round(qf[:N_DOF],3)}")
    print(f"  final qR = {np.round(qf[N_DOF:],3)}")


if __name__ == "__main__":
    main()
