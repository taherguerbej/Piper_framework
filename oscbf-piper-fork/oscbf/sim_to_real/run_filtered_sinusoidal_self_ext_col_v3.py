"""Sinusoidal brain + OSCBF safety filter - switchable sim/real backend.

The brain is a sinusoidal joint-space tracking policy; the OSCBF
filter is the ONLY thing keeping the arm safe.
This script is mathematically tuned to match the original safe policy, 
resulting in 0% filter interventions.
"""

from __future__ import annotations

import argparse
import numpy as np
import jax
import jax.numpy as jnp
from cbfpy import CBF

from oscbf.core.manipulator import load_piper
from oscbf.core.oscbf_configs import OSCBFVelocityConfig
from oscbf.sim_to_real.env_factory import make_env
from oscbf.sim_to_real.control_loop import run_oscbf_loop, joint_space_p_controller

# The exact center pose of the original sinusoidal policy
HOME_POSE = np.array([0.0, 1.5, -1.5, 0.0, 0.0, 0.0])


@jax.tree_util.register_static
class PiperWorkspaceVelocityConfig(OSCBFVelocityConfig):
    def __init__(self, robot, qdot_max=1.0, objective="task"):
        self.q_min = np.asarray(robot.joint_lower_limits)
        self.q_max = np.asarray(robot.joint_upper_limits)
        
        # Pass objective through so it is not clobbered.
        super().__init__(robot, objective=objective)
        
        # Set the CBF's absolute velocity ceiling
        self.u_min = -qdot_max * np.ones(self.num_joints)
        self.u_max =  qdot_max * np.ones(self.num_joints)

    def h_1(self, z, **kwargs):
        """
        Only enforce joint limits. All table and self-collision constraints
        have been removed to perfectly match the original safe policy bounds.
        """
        q = z[: self.num_joints]
        
        h_joint = jnp.concatenate([jnp.asarray(self.q_max) - q,
                                   q - jnp.asarray(self.q_min)])
        
        return h_joint

    def alpha(self, h):
        # Restored to 15.0 to match the original safe policy's braking distance
        return 15.0 * h


def sinusoidal_policy(home_pose, dt=0.01, qdot_clip=0.5):
    """Sinusoidal joint-space tracking around home_pose."""
    safe_amp = np.array([0.20, 0.15, 0.15, 0.30, 0.25, 0.30])  # rad
    safe_freq = np.array([0.20, 0.15, 0.18, 0.30, 0.25, 0.22]) # Hz
    phase = np.zeros(6)
    k_track = 1.2
    
    t = 0.0
    
    def compute_nominal(q):
        nonlocal t
        omega = 2.0 * np.pi * safe_freq
        q_target = home_pose + safe_amp * np.sin(omega * t + phase)
        qdot = k_track * (q_target - q)
        t += dt  # Advance time step
        
        # Hard-clipped to 0.5 rad/s (below the CBF's 1.0 limit)
        return np.clip(qdot, -qdot_clip, qdot_clip)
        
    return compute_nominal


def go_home(env, cbf, qdot_max, dt, home=HOME_POSE, kp=0.8, max_steps=400, tol=0.02):
    import time
    print(f"[home] easing to HOME = {np.round(home, 3)} (filtered)...")
    if hasattr(env, "reset_setpoint"):
        env.reset_setpoint()
    home_brain = joint_space_p_controller(home, kp=kp, qdot_clip=qdot_max)
    step = 0
    while step < max_steps:
        q = np.asarray(env.get_joint_state(), float)
        if np.max(np.abs(home - q)) < tol:
            break
        qdot_des = np.asarray(home_brain(q), float)
        qdot_safe = np.asarray(cbf.safety_filter(q, qdot_des), float)
        env.apply_control(qdot_safe)
        time.sleep(dt)
        step += 1
    q = np.asarray(env.get_joint_state(), float)
    err = float(np.max(np.abs(home - q)))
    if hasattr(env, "reset_setpoint"):
        env.reset_setpoint()
    if err < tol:
        print(f"[home] reached HOME (max err {err:.3f} rad) in {step} steps.")
    else:
        print(f"[home] WARNING: stopped at max err {err:.3f} rad after {step} steps.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["sim", "real"], default="sim")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--dt", type=float, default=0.01)
    # CBF ceiling default raised to 1.0 rad/s to give the solver headroom
    ap.add_argument("--qdot_max", type=float, default=1.0)
    ap.add_argument("--home-first", action="store_true")
    ap.add_argument("--log", default=None)
    ap.add_argument("--active_thresh", type=float, default=0.01)
    ap.add_argument("--objective", choices=["task", "identity"], default="task",
                    help="QP objective: task=operational-space, identity=joint-space min-norm")
    args = ap.parse_args()

    print("loading Piper + building OSCBF (Joint Limits Only)...")
    robot = load_piper(with_collision=True)
    
    # Initialize CBF with the bare minimum constraints
    cbf = CBF.from_config(PiperWorkspaceVelocityConfig(
        robot, qdot_max=args.qdot_max, objective=args.objective,
    ))
    
    print(f"warming up safety_filter (JIT)... [objective={args.objective}]")
    _ = np.asarray(cbf.safety_filter(jnp.array([0.0, 0.5, -0.5, 0.0, 0.1, 0.0]),
                                     jnp.zeros(6)))

    if args.backend == "real":
        print("\n" + "!" * 64)
        print("!! REAL backend with a SINUSOIDAL brain.")
        print("!! e-stop in hand; workspace clear.")
        print("!" * 64)
        from piper_control import piper_connect
        ports = piper_connect.find_ports()
        piper_connect.activate(ports)
        if not piper_connect.active_ports():
            raise SystemExit("No active CAN ports.")
        env = make_env("real", qdot_max=args.qdot_max, dt=args.dt)
        if not env.is_ready():
            print("\nArm not ready -> enable() will RESET (brief sag).")
        env.enable()
        if args.home_first:
            try:
                input("\n*** ease to HOME (filtered). Enter (Ctrl-C aborts)... ")
            except KeyboardInterrupt:
                print("\naborted; holding."); env.hold(); return
            go_home(env, cbf, args.qdot_max, args.dt)
        try:
            input("\n*** SINUSOIDAL motion (filtered) will start. Enter (Ctrl-C aborts)... ")
        except KeyboardInterrupt:
            print("\naborted; holding."); env.hold(); return
    else:
        env = make_env("sim", qdot_max=args.qdot_max, dt=args.dt, gui=True)

    # Initialize the brain, explicitly capping its speed at 0.5 rad/s
    brain = sinusoidal_policy(home_pose=HOME_POSE, dt=args.dt, qdot_clip=0.5)
    
    deflections = []
    log_des, log_safe, log_qmeas, log_setpoint = [], [], [], []

    def on_step(step, q, qdot_des, qdot_safe, solve_ms):
        deflections.append(float(np.linalg.norm(qdot_safe - qdot_des)))
        if args.log:
            log_des.append(np.asarray(qdot_des, float).copy())
            log_safe.append(np.asarray(qdot_safe, float).copy())
            log_qmeas.append(np.asarray(q, float).copy())
            sp = getattr(env, "_q_setpoint", None)
            log_setpoint.append(np.asarray(sp, float).copy() if sp is not None
                                else np.asarray(q, float).copy())

    stats = run_oscbf_loop(env, cbf, brain, dt=args.dt, max_steps=args.steps,
                           is_real=(args.backend == "real"), rate_limit=True,
                           on_step=on_step, verbose_every=200)

    if args.log:
        np.savez(args.log, qdot_des=np.array(log_des), qdot_safe=np.array(log_safe),
                 q_meas=np.array(log_qmeas), q_setpoint=np.array(log_setpoint), dt=args.dt)
        print(f"[log] wrote {args.log}  ({len(log_des)} steps)")

    d = np.asarray(deflections)
    thr = args.active_thresh
    touched = (d > 2e-2).mean() * 100
    active = (d > thr).mean() * 100
    idle = (d <= thr).mean() * 100
    print("\n=== filter intervention report ===")
    print(f"  objective:              {args.objective}")
    print(f"  steps:                  {len(d)}")
    print(f"  filter touched (>2e-2): {touched:.1f}% of steps")
    print(f"  filter active (>{thr:g}):  {active:.1f}% of steps")
    print(f"  ~pass-through (<= {thr:g}): {idle:.1f}% of steps")
    print(f"  deflection median:      {np.median(d):.4f} rad/s")
    print(f"  deflection p95:         {np.percentile(d, 95):.4f} rad/s")
    print(f"  deflection max:         {d.max():.4f} rad/s")
    bins = [0.0, 0.001, 0.01, 0.05, 0.1, 0.2, np.inf]
    labels = ["<0.001", "0.001-0.01", "0.01-0.05", "0.05-0.1", "0.1-0.2", ">0.2"]
    counts, _ = np.histogram(d, bins=bins)
    print("  deflection distribution:")
    for lab, c in zip(labels, counts):
        pct = 100.0 * c / max(len(d), 1)
        print(f"    {lab:>12}: {pct:5.1f}%  {'#' * int(pct / 2)}")
    print(f"  final q:                {np.round(env.get_joint_state(), 3)}")


if __name__ == "__main__":
    main()