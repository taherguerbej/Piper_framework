"""Dual-arm Piper, OSCBF-filtered: per-arm stack + inter-arm collision.

Two arms driven by independent (random or sinusoidal) brains through ONE
12-DOF safety filter that enforces, for each arm, joint limits + table +
self-collision + base keep-out, AND the inter-arm mutual collision avoidance.

    python -m oscbf.dual_arm.run_dual_filtered --backend sim
    python -m oscbf.dual_arm.run_dual_filtered --backend sim --brain random
    python -m oscbf.dual_arm.run_dual_filtered --backend sim --no_filter   # parity

Build incrementally / verify: the inter-arm clearance should stay >= 0 with the
filter on. Run --no_filter to confirm the arms WOULD collide without it.
"""

from __future__ import annotations

import argparse
import time
import numpy as np
import jax.numpy as jnp
from cbfpy import CBF

from oscbf.core.manipulator import load_piper
from oscbf.dual_arm.dual_env import make_dual_env, N_DOF
from oscbf.dual_arm.dual_config import DualPiperFullConfig
from oscbf.dual_arm.dual_policy_deploy import dual_check_health
from oscbf.robot_ops.safety import SafeSession, gated_enable
from oscbf.dual_arm.can_ports import (
    CAN_HELP_LEFT, CAN_HELP_RIGHT, apply_to_args,
)
from oscbf.dual_arm.filter_diag import FilterDiagnostics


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
    ap.add_argument("--backend", choices=["sim", "real"], default="sim")
    ap.add_argument("--brain", choices=["sinusoid", "random"], default="sinusoid")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--qdot_max", type=float, default=0.3,
                    help="rad/s, all 12 joints - for --backend real, pass a "
                         "conservative value explicitly (e.g. 0.15) for a first run")
    ap.add_argument("--alpha_gain", type=float, default=15.0,
                    help="CBF class-K gain (alpha = gain*h). 15.0 is the "
                         "long-standing dual default; 4.0 measured better in the "
                         "random-brain collision regime but is NOT validated for "
                         "the joint-limit-bound policy workload.")
    ap.add_argument("--sigma", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_filter", action="store_true",
                    help="parity check only - refuses to run with --backend real")
    ap.add_argument("--objective", choices=["task", "identity"], default="identity")
    ap.add_argument("--can-left", default=None,
                    help="--backend real only; " + CAN_HELP_LEFT)
    ap.add_argument("--can-right", default=None,
                    help="--backend real only; " + CAN_HELP_RIGHT)
    ap.add_argument("--yes", action="store_true",
                    help="--backend real only: skip the gated_enable prompt")
    ap.add_argument("--base-sep", type=float, default=0.32,
                    help="center-to-center base separation [m]. Default 0.32 = "
                         "the MEASURED physical rig (2026-07-16). Left base at "
                         "+sep/2 y, right at -sep/2 y (training-URDF convention; "
                         "dual_config.py's legacy constants are the opposite sign).")
    ap.add_argument("--mode", choices=["dry", "hold", "live"], default="dry",
                    help="--backend real only, reality ladder (ignored for --backend "
                         "sim, which always runs live in PyBullet): "
                         "dry = no enable, no commands, print brain/filter output only; "
                         "hold = enabled, but commands hold current position; "
                         "live = the real thing")
    args = ap.parse_args()
    if args.backend == "real":
        apply_to_args(args)   # --backend sim never touches CAN

    if args.backend == "real" and args.no_filter:
        raise SystemExit("[run_dual_filtered] --no_filter with --backend real refused: "
                          "that is an unfiltered dual-arm collision test against live "
                          "hardware. Use --backend sim for the no_filter parity check.")

    offset_left = (0.0, +args.base_sep / 2.0, 0.0)
    offset_right = (0.0, -args.base_sep / 2.0, 0.0)

    print("loading two Pipers + building dual OSCBF...")
    print(f"[boot] base separation {args.base_sep:.3f} m -> "
          f"left {offset_left}, right {offset_right}")
    left = load_piper(with_collision=True)
    # Right arm's camera bracket is bolted 180° opposite the left's (physical
    # rig fact, confirmed 2026-07-21) — use the mirrored collision spheres.
    right = load_piper(with_collision=True, zed_mirrored=True)
    cfg = DualPiperFullConfig(left, right,
                              base_offset_left=offset_left,
                              base_offset_right=offset_right,
                              alpha_gain=args.alpha_gain,
                              qdot_max=args.qdot_max,
                              objective=args.objective)
    cbf = CBF.from_config(cfg)
    diag = FilterDiagnostics(cbf, cfg, args.qdot_max)

    # barrier accounting
    KL = int(np.asarray(left.link_collision_data(jnp.zeros(6))).shape[0])
    KR = int(np.asarray(right.link_collision_data(jnp.zeros(6))).shape[0])
    print(f"[boot] dual barriers: per-arm stack x2 + inter-arm ({KL}x{KR}={KL*KR})")
    print(f"       objective={args.objective}  alpha={args.alpha_gain}h  "
          f"qdot_max={args.qdot_max}")

    # JIT warmup
    z0 = np.concatenate([[0,1.5,-1.5,0,0,0],[0,1.5,-1.5,0,0,0]]).astype(float)
    _ = np.asarray(cbf.safety_filter(z0, np.zeros(2*N_DOF)))

    is_real = args.backend == "real"
    if is_real:
        print("\n" + "!" * 64)
        print(f"!! REAL backend, mode={args.mode}, {args.brain.upper()} brain, dual-arm filtered.")
        print("!! Filter: per-arm stack x2 (limits+table+self-coll+base) + inter-arm.")
        print("!! e-stop in hand; workspace clear between the two arms.")
        print("!" * 64)
        from piper_control import piper_connect
        ports = piper_connect.find_ports()
        piper_connect.activate(ports)
        if not piper_connect.active_ports():
            raise SystemExit("[run_dual_filtered] no active CAN ports (check both "
                              "USB-CAN adapters are plugged in).")
        env = make_dual_env("real", can_port_left=args.can_left, can_port_right=args.can_right,
                            dt=args.dt, qdot_max=args.qdot_max)
    else:
        env = make_dual_env("sim", dt=args.dt, qdot_max=args.qdot_max, gui=True,
                            offset_left=offset_left, offset_right=offset_right,
                            q_init_left=(-0.1281, -0.0224, -0.0673, 0.0, 0.262, -0.5089),
                            q_init_right=(0.1281, 0.0224, 0.0673, 0.0, -0.262, 0.5089))

    if args.brain == "random":
        brain = dual_random(dt=args.dt, sigma=args.sigma,
                            qdot_clip=args.qdot_max, seed=args.seed)
    else:
        brain = dual_sinusoid(dt=args.dt, qdot_clip=args.qdot_max)

    bL = np.asarray(offset_left); bR = np.asarray(offset_right)
    n_active = 0
    min_inter_log = []
    deflections = []

    session = SafeSession(env) if is_real else _NullCtx(env)
    with session:
        if is_real and args.mode in ("hold", "live"):
            if not gated_enable(env, auto_yes=args.yes):
                print("[run_dual_filtered] enable aborted; exiting.")
                return 1
            if args.mode == "live":
                # second, separate gate (mirrors sim_to_real/run_filtered_smooth.py):
                # enabling the arm and starting to command it are two different
                # decisions, each worth its own confirmation.
                try:
                    input("\n*** dual-arm FILTERED motion will start. Enter "
                          "(Ctrl-C aborts)... ")
                except (KeyboardInterrupt, EOFError):
                    print("\n[run_dual_filtered] aborted; holding.")
                    return 1

        print(f"[loop] {args.steps} steps  mode={args.mode if is_real else 'live'}  "
              f"{'NO FILTER' if args.no_filter else 'filtered'}  backend={args.backend}")
        for k in range(args.steps):
            z = env.get_joint_state()             # (12,)
            u_des = np.asarray(brain(z), float)
            if args.no_filter:
                u_cmd = np.clip(u_des, -args.qdot_max, args.qdot_max)
            else:
                u_safe = np.asarray(cbf.safety_filter(z, u_des), float)
                u_cmd = u_safe
                # (B4) decomposed: benign qdot_max saturation vs real barrier
                # work. The old aggregate |u_safe - u_des| conflated the two and
                # was dominated by saturation (VERIFICATION_findings.md, A3).
                sd = diag.step(z, u_des, u_safe)
                deflections.append(sd.barrier_norm)
                if sd.barrier_norm > 1e-2:
                    n_active += 1

            if is_real:
                if args.mode == "live":
                    env.apply_control(u_cmd)
                elif args.mode == "hold":
                    env.apply_control(np.zeros(2 * N_DOF))
                # dry: no apply_control call at all - read-only
            else:
                env.apply_control(u_cmd)
                env.step()

            # inter-arm clearance diagnostic (world frame)
            qL, qR = z[:N_DOF], z[N_DOF:]
            colL = np.asarray(left.link_collision_data(jnp.asarray(qL)))
            colR = np.asarray(right.link_collision_data(jnp.asarray(qR)))
            pL = colL[:, :3] + bL; pR = colR[:, :3] + bR
            d_inter = (np.linalg.norm(pL[:, None, :] - pR[None, :, :], axis=-1)
                       - (colL[:, 3, None] + colR[None, :, 3]))
            min_inter_log.append(float(d_inter.min()))

            if k % 200 == 0:
                tag = "(filt off)" if args.no_filter else f"active {n_active}/{k+1}"
                print(f"  step {k:5d}  min_inter={min_inter_log[-1]:+.3f}m  {tag}")
                if is_real and args.mode in ("hold", "live"):
                    for p in dual_check_health(env):
                        print(f"  health: {p}")
            time.sleep(args.dt)

        env.hold()
        print(f"\n[done] {args.steps} steps")
        print(f"  min inter-arm clearance : {min(min_inter_log):+.3f} m")
        print(f"  inter-arm collision frames: {sum(1 for c in min_inter_log if c < 0)}/{args.steps}")
        if not args.no_filter:
            d = np.asarray(deflections)
            print(f"  barrier active (>1e-2)  : {n_active}/{args.steps} "
                  f"({100*n_active/max(len(d),1):.0f}%)")
            print(f"  barrier_defl median/max : {np.median(d):.4f} / {d.max():.4f} rad/s")
            print(diag.summary())
    return 0


class _NullCtx:
    """sim backend: no gated_enable/SafeSession needed - PyBullet has nothing
    to hold or leave safely enabled."""

    def __init__(self, env):
        self.env = env

    def __enter__(self):
        return self.env

    def __exit__(self, exc_type, exc, tb):
        return False


if __name__ == "__main__":
    main()
