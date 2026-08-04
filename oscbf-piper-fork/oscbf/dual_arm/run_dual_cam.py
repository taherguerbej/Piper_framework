"""Dual-arm Piper, OSCBF-filtered: per-arm stack + inter-arm collision.

Two arms driven by independent (random or sinusoidal) brains through ONE
12-DOF safety filter. 

*INCLUDES LIVE REAL-TIME REALSENSE CAMERA WINDOW*
"""

from __future__ import annotations

import argparse
import time
import numpy as np
import jax.numpy as jnp
import cv2  # Added OpenCV for real-time video
from cbfpy import CBF

from oscbf.core.manipulator import load_piper
from oscbf.dual_arm.dual_env import make_dual_env, N_DOF, OFFSET_LEFT, OFFSET_RIGHT
from oscbf.dual_arm.dual_config import DualPiperFullConfig


# ---- brains (12-DOF: concat left, right) ----
def dual_sinusoid(dt=0.01, amp=0.15, qdot_clip=0.3):
    freq_L = np.array([0.20, 0.15, 0.18, 0.30, 0.25, 0.22])
    freq_R = np.array([0.18, 0.17, 0.20, 0.27, 0.30, 0.20])
    phase_R = np.array([1.0, 1.5, 0.5, 2.0, 1.0, 1.5])
    t = 0.0
    def compute(z):
        nonlocal t
        wL = 2*np.pi*freq_L; wR = 2*np.pi*freq_R
        qdotL = amp * wL * np.cos(wL*t)
        qdotR = amp * wR * np.cos(wR*t + phase_R)
        t += dt
        return np.clip(np.concatenate([qdotL, qdotR]), -qdot_clip, qdot_clip)
    return compute


def dual_random(dt=0.01, sigma=0.25, theta=0.6, qdot_clip=0.3, seed=0):
    rng = np.random.default_rng(seed)
    v = np.zeros(2*N_DOF)
    def compute(z):
        nonlocal v
        v = v - theta*v*dt + sigma*np.sqrt(dt)*rng.standard_normal(2*N_DOF)
        return np.clip(v, -qdot_clip, qdot_clip)
    return compute


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["sim"], default="sim")
    ap.add_argument("--brain", choices=["sinusoid", "random"], default="random")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--qdot_max", type=float, default=0.3)
    ap.add_argument("--alpha_gain", type=float, default=15.0)
    ap.add_argument("--sigma", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_filter", action="store_true")
    ap.add_argument("--objective", choices=["task", "identity"], default="identity")
    args = ap.parse_args()

    print("loading two Pipers + building dual OSCBF...")
    left = load_piper(with_collision=True)
    # Right arm's camera bracket is bolted 180° opposite the left's (physical
    # rig fact, confirmed 2026-07-21) — use the mirrored collision spheres.
    right = load_piper(with_collision=True, zed_mirrored=True)
    cfg = DualPiperFullConfig(left, right,
                              alpha_gain=args.alpha_gain,
                              qdot_max=args.qdot_max,
                              objective=args.objective)
    cbf = CBF.from_config(cfg)

    # barrier accounting
    KL = int(np.asarray(left.link_collision_data(jnp.zeros(6))).shape[0])
    KR = int(np.asarray(right.link_collision_data(jnp.zeros(6))).shape[0])
    print(f"[boot] dual barriers: per-arm stack x2 + inter-arm ({KL}x{KR}={KL*KR})")
    print(f"       objective={args.objective}  alpha={args.alpha_gain}h  "
          f"qdot_max={args.qdot_max}")

    # JIT warmup
    z0 = np.concatenate([[0,1.5,-1.5,0,0,0],[0,1.5,-1.5,0,0,0]]).astype(float)
    _ = np.asarray(cbf.safety_filter(z0, np.zeros(2*N_DOF)))

    env = make_dual_env("sim", dt=args.dt, qdot_max=args.qdot_max, gui=True,
                        q_init_left=(-0.1281, -0.0224, -0.0673, 0.0, 0.262, -0.5089),
                        q_init_right=(0.1281, 0.0224, 0.0673, 0.0, -0.262, 0.5089))

    if args.brain == "random":
        brain = dual_random(dt=args.dt, sigma=args.sigma,
                            qdot_clip=args.qdot_max, seed=args.seed)
    else:
        brain = dual_sinusoid(dt=args.dt, qdot_clip=args.qdot_max)

    # --- CAMERA SETUP ---
    # ZED X (left optical) wrist cameras are created by DualSimPiperEnv.
    print("[Camera] ZED dual feed enabled (left+right arms).")
    # --------------------

    bL = np.asarray(OFFSET_LEFT); bR = np.asarray(OFFSET_RIGHT)
    n_active = 0
    min_inter_log = []
    deflections = []

    print(f"[loop] {args.steps} steps  {'NO FILTER' if args.no_filter else 'filtered'}")
    for k in range(args.steps):
        z = env.get_joint_state()             # (12,)
        u_des = np.asarray(brain(z), float)
        if args.no_filter:
            u_cmd = np.clip(u_des, -args.qdot_max, args.qdot_max)
        else:
            u_safe = np.asarray(cbf.safety_filter(z, u_des), float)
            u_cmd = u_safe
            defl = float(np.linalg.norm(u_safe - u_des))
            deflections.append(defl)
            if defl > 1e-2:
                n_active += 1
        env.apply_control(u_cmd)
        env.step()

        # --- LIVE CAMERA RENDER ---
        # Render every 2nd frame (50 fps sim -> 25 fps video) to keep simulation fast
        if k % 2 == 0:
            obs = env.get_camera_obs()
            rgb_l, _ = obs["left"]
            rgb_r, _ = obs["right"]
            bgr_l = cv2.cvtColor(rgb_l, cv2.COLOR_RGB2BGR)
            bgr_r = cv2.cvtColor(rgb_r, cv2.COLOR_RGB2BGR)
            cv2.imshow("Left Arm ZED", bgr_l)
            cv2.imshow("Right Arm ZED", bgr_r)
            cv2.waitKey(1)
        # ---------------------

        # inter-arm clearance diagnostic (world frame)
        qL, qR = z[:N_DOF], z[N_DOF:]
        colL = np.asarray(left.link_collision_data(jnp.asarray(qL)))
        colR = np.asarray(right.link_collision_data(jnp.asarray(qR)))
        pL = colL[:, :3] + bL; pR = colR[:, :3] + bR
        d_inter = (np.linalg.norm(pL[:, None, :] - pR[None, :, :], axis=-1)
                   - (colL[:, 3, None] + colR[None, :, 3]))
        min_inter_log.append(float(d_inter.min()))

        if k % 100 == 0:
            tag = "(filt off)" if args.no_filter else f"active {n_active}/{k+1}"
            print(f"  step {k:5d}  min_inter={min_inter_log[-1]:+.3f}m  {tag}")
            
        # Give the simulation loop a tiny breather to keep timing realistic
        time.sleep(args.dt / 2.0) 

    env.hold()
    cv2.destroyAllWindows()  # Close the live feed window when done
    
    print(f"\n[done] {args.steps} steps")
    print(f"  min inter-arm clearance : {min(min_inter_log):+.3f} m")
    print(f"  inter-arm collision frames: {sum(1 for c in min_inter_log if c < 0)}/{args.steps}")
    if not args.no_filter:
        d = np.asarray(deflections)
        print(f"  filter active (>1e-2)   : {n_active}/{args.steps} "
              f"({100*n_active/max(len(d),1):.0f}%)")
        print(f"  deflection median/max   : {np.median(d):.4f} / {d.max():.4f} rad/s")


if __name__ == "__main__":
    main()