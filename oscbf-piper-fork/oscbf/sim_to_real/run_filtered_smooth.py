"""Smooth brain + OSCBF safety filter - switchable sim/real, two brains.

Smoothness comes from TWO independent mechanisms:

  (B) ACCELERATION LIMIT (slew-rate clamp on the output velocity).
      |qdot[t] - qdot[t-1]| <= accel_max * dt, applied to the FILTERED command
      every step. This makes the executed velocity continuous BY CONSTRUCTION,
      regardless of what the brain asks or how the filter intervenes. It is the
      real cure for discontinuous motion.

  (C) MINIMUM-JERK WAYPOINT BRAIN (--brain waypoint).
      Instead of an aimless random walk, sample random joint-space targets and
      move between them along quintic minimum-jerk profiles (smooth accelerate
      -> cruise -> decelerate). Looks purposeful; naturally smooth.

  The default --brain ou is the Ornstein-Uhlenbeck random walk (gentler
  defaults than before); the accel limit smooths whichever brain you pick.

Barriers (unchanged): joint limits + EE box + table (dense) + self-collision
+ base keep-out (reduced).

    python -m oscbf.sim_to_real.run_filtered_smooth --backend sim
    python -m oscbf.sim_to_real.run_filtered_smooth --backend sim --brain waypoint
    python -m oscbf.sim_to_real.run_filtered_smooth --backend real --brain waypoint \
        --dt 0.005 --qdot_max 0.25 --accel_max 0.5 --log run.npz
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


# Open, non-singular "ready" pose: elbow up and forward, well clear of the
# table, self-collision, and base keep-out -> homing reaches it reliably.
HOME_POSE = np.array([0.0, 0.5, -0.5, 0.0, 0.1, 0.0])


# ----------------------------------------------------------- the CBF config
@jax.tree_util.register_static
class PiperWorkspaceVelocityConfig(OSCBFVelocityConfig):
    """Velocity OSCBF: joint limits + EE box + table(dense) + self-coll(reduced)."""

    def __init__(self, robot, ee_min, ee_max, margin=0.02,
                 qdot_max=0.3, table_z=0.0, table_margin=0.02):
        self.q_min = np.asarray(robot.joint_lower_limits)
        self.q_max = np.asarray(robot.joint_upper_limits)
        self.ee_min = np.asarray(ee_min) + margin
        self.ee_max = np.asarray(ee_max) - margin
        self.table_z = float(table_z) + float(table_margin)
        super().__init__(robot)
        self.u_min = -qdot_max * np.ones(self.num_joints)
        self.u_max =  qdot_max * np.ones(self.num_joints)

    def h_1(self, z, **kwargs):
        q = z[: self.num_joints]
        ee = self.robot.ee_position(q)

        dense = self.robot.link_collision_data(q)
        h_table = dense[:, 2] - dense[:, 3] - self.table_z

        sc = self.robot.link_self_collision_data(q)
        sc_pos = sc[:, :3]; sc_rad = sc[:, 3]
        pairs = jnp.asarray(self.robot.self_collision_pairs, dtype=jnp.int32)
        h_self = (jnp.linalg.norm(sc_pos[pairs[:, 1]] - sc_pos[pairs[:, 0]], axis=-1)
                  - sc_rad[pairs[:, 0]] - sc_rad[pairs[:, 1]])

        base_pos = jnp.asarray(self.robot.base_self_collision_position)
        base_rad = self.robot.base_self_collision_radius
        base_idxs = jnp.asarray(self.robot.base_self_collision_idxs, dtype=jnp.int32)
        h_base = (jnp.linalg.norm(sc_pos[base_idxs] - base_pos, axis=-1)
                  - sc_rad[base_idxs] - base_rad)

        h_joint = jnp.concatenate([jnp.asarray(self.q_max) - q,
                                   q - jnp.asarray(self.q_min)])
        h_box = jnp.concatenate([jnp.asarray(self.ee_max) - ee,
                                 ee - jnp.asarray(self.ee_min)])
        return jnp.concatenate([h_joint, h_box, h_table, h_self, h_base])

    def alpha(self, h):
        return 10.0 * h


# ----------------------------------------------------- brains (Layer 1)
def ou_random_policy(n=6, sigma=0.12, theta=1.0, dt=0.01, qdot_clip=0.3,
                     seed=None):
    """Gentler Ornstein-Uhlenbeck walk (lower sigma, stronger mean reversion)."""
    rng = np.random.default_rng(seed)
    v = np.zeros(n)

    def compute_nominal(q):
        nonlocal v
        v = v - theta * v * dt + sigma * np.sqrt(dt) * rng.standard_normal(n)
        return np.clip(v, -qdot_clip, qdot_clip)

    return compute_nominal


def waypoint_minjerk_policy(q_min, q_max, dt=0.01, qdot_clip=0.3,
                            seg_time=3.0, margin=0.15, seed=None):
    """Minimum-jerk waypoint brain (C).

    Samples random joint-space targets inside [q_min+margin, q_max-margin] and
    moves between them along a quintic minimum-jerk position profile. Returns
    the profile's instantaneous velocity as the nominal command. Smooth by
    construction (zero velocity & accel at each waypoint).

    The OSCBF filter still runs on top, so the waypoints don't need to be
    collision-free - the filter handles safety; the brain handles smoothness.
    """
    rng = np.random.default_rng(seed)
    lo = np.asarray(q_min, float) + margin
    hi = np.asarray(q_max, float) - margin
    lo = np.minimum(lo, hi - 1e-3)  # guard if range < 2*margin

    state = {"q0": None, "q1": None, "t": 0.0, "T": float(seg_time)}

    def _new_segment(q_start):
        state["q0"] = np.asarray(q_start, float).copy()
        state["q1"] = rng.uniform(lo, hi)
        state["t"] = 0.0

    def compute_nominal(q):
        if state["q0"] is None:
            _new_segment(q)
        state["t"] += dt
        s = min(state["t"] / state["T"], 1.0)
        # quintic min-jerk: position s-curve, velocity profile below
        # pos(s)   = q0 + (q1-q0)*(10 s^3 - 15 s^4 + 6 s^5)
        # dpos/dt  = (q1-q0)*(30 s^2 - 60 s^3 + 30 s^4) / T
        dq = state["q1"] - state["q0"]
        vel = dq * (30*s**2 - 60*s**3 + 30*s**4) / state["T"]
        if s >= 1.0:
            _new_segment(state["q1"])  # chain to a new target from here
        return np.clip(vel, -qdot_clip, qdot_clip)

    return compute_nominal


# ----------------------------------------------- acceleration limiter (B)
class AccelLimiter:
    """Slew-rate clamp on the output velocity: |dqdot| <= accel_max * dt.

    Wraps any compute_nominal AND is also applied to the filtered command in
    the loop callback - here we wrap the brain so the FILTER sees an already
    smooth desired velocity. (We also clamp post-filter; see main.)
    """
    def __init__(self, accel_max, dt, n=6):
        self.amax = float(accel_max)
        self.dt = float(dt)
        self.prev = np.zeros(n)

    def __call__(self, qdot):
        qdot = np.asarray(qdot, float)
        dv_max = self.amax * self.dt
        dv = np.clip(qdot - self.prev, -dv_max, dv_max)
        self.prev = self.prev + dv
        return self.prev.copy()

    def reset(self, v0=None):
        self.prev = np.zeros_like(self.prev) if v0 is None else np.asarray(v0, float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["sim", "real"], default="sim")
    ap.add_argument("--brain", choices=["ou", "waypoint"], default="waypoint")
    ap.add_argument("--steps", type=int, default=4000,
                    help="loop steps (4000 @ 200Hz = 20 s)")
    ap.add_argument("--dt", type=float, default=0.005, help="loop dt (200 Hz)")
    ap.add_argument("--qdot_max", type=float, default=0.25)
    ap.add_argument("--accel_max", type=float, default=0.5,
                    help="max joint acceleration (rad/s^2) for the slew limit")
    ap.add_argument("--sigma", type=float, default=0.12, help="OU noise scale")
    ap.add_argument("--seg_time", type=float, default=3.0,
                    help="waypoint segment duration (s)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--home-first", action="store_true")
    ap.add_argument("--log", default=None)
    args = ap.parse_args()

    print("loading Piper + building OSCBF (smooth brain + accel limit)...")
    robot = load_piper(with_collision=True)
    EE_MIN = (0.05, -0.36, 0.05)
    EE_MAX = (0.32, 0.20, 0.5)
    cbf = CBF.from_config(PiperWorkspaceVelocityConfig(
        robot, EE_MIN, EE_MAX, qdot_max=args.qdot_max,
        table_z=0.0, table_margin=0.05))
    print("warming up safety_filter (JIT)...")
    _ = np.asarray(cbf.safety_filter(jnp.array([0.0, 0.5, -0.5, 0.0, 0.1, 0.0]),
                                     jnp.zeros(6)))

    # --- env ---
    if args.backend == "real":
        print("\n" + "!" * 64)
        print(f"!! REAL backend, {args.brain.upper()} brain, accel-limited.")
        print("!! Filter: limits + EE box + table + self-collision + base.")
        print("!! e-stop in hand; workspace clear.")
        print("!" * 64)
        from piper_control import piper_connect
        ports = piper_connect.find_ports()
        piper_connect.activate(ports)
        if not piper_connect.active_ports():
            raise SystemExit("No active CAN ports.")
        env = make_env("real", qdot_max=args.qdot_max, dt=args.dt)
        # SAFETY: the reset inside enable() power-cycles and the arm SAGS/DROPS.
        # Never let that happen unprompted. If a reset is needed, confirm first.
        if not env.is_ready():
            print("\n" + "#" * 64)
            print("# Arm is NOT enabled. Enabling will RESET it:")
            print("#   the arm briefly DEPOWERS and will SAG/DROP under gravity.")
            print("#   Put it in a safe, compact, supported pose NOW.")
            print("#" * 64)
            try:
                input("Press Enter to RESET + enable (Ctrl-C to abort)... ")
            except KeyboardInterrupt:
                print("\naborted; arm left untouched (not enabled).")
                return
        env.enable()  # only resets after the confirmation above (or no-op if ready)

        if args.home_first:
            try:
                input("\n*** ease to HOME first. Enter (Ctrl-C aborts)... ")
            except KeyboardInterrupt:
                env.hold(); return
            _go_home(env, robot, args.qdot_max, args.dt)
        try:
            input("\n*** SMOOTH motion (filtered) will start. Enter "
                  "(Ctrl-C aborts)... ")
        except KeyboardInterrupt:
            print("\naborted; holding."); env.hold(); return
    else:
        env = make_env("sim", qdot_max=args.qdot_max, dt=args.dt, gui=True)

    # --- brain ---
    if args.brain == "ou":
        brain = ou_random_policy(sigma=args.sigma, theta=1.0, dt=args.dt,
                                 qdot_clip=args.qdot_max, seed=args.seed)
    else:
        brain = waypoint_minjerk_policy(
            np.asarray(robot.joint_lower_limits),
            np.asarray(robot.joint_upper_limits),
            dt=args.dt, qdot_clip=args.qdot_max,
            seg_time=args.seg_time, seed=args.seed)

    # --- acceleration limiter (applied to the FILTERED command, post-filter) ---
    accel = AccelLimiter(args.accel_max, args.dt, n=6)
    # anchor the limiter to the current velocity (~0 at rest)
    accel.reset(np.zeros(6))

    # We wrap the FILTER output through the accel limiter by intercepting in a
    # custom loop (run_oscbf_loop calls brain->filter->apply). To keep the
    # backend-agnostic loop, we instead wrap the brain so the filter receives a
    # smooth desired velocity, AND we re-clamp after the filter using on_step's
    # access. Simpler + correct: do our own tight loop here.
    import time
    deflections = []
    log_des, log_safe, log_qmeas, log_set = [], [], [], []
    prev_safe = np.zeros(6)
    dv_max = args.accel_max * args.dt

    print(f"[loop] starting dt={args.dt} ({1/args.dt:.0f} Hz) brain={args.brain} "
          f"accel_max={args.accel_max} max_steps={args.steps}")
    try:
        for step in range(args.steps):
            t0 = time.perf_counter()
            q = np.asarray(env.get_joint_state(), float)
            qdot_des = np.asarray(brain(q), float)
            qdot_safe = np.asarray(cbf.safety_filter(q, qdot_des), float)
            # (B) acceleration limit on the EXECUTED command
            dv = np.clip(qdot_safe - prev_safe, -dv_max, dv_max)
            qdot_cmd = prev_safe + dv
            prev_safe = qdot_cmd
            env.apply_control(qdot_cmd)
            if not (args.backend == "real"):
                env.step()
            deflections.append(float(np.linalg.norm(qdot_cmd - qdot_des)))
            if args.log:
                log_des.append(qdot_des.copy())
                log_safe.append(qdot_cmd.copy())
                log_qmeas.append(q.copy())
                sp = getattr(env, "_q_setpoint", None)
                log_set.append(np.asarray(sp, float).copy() if sp is not None
                               else q.copy())
            if step % 400 == 0:
                print(f"  step {step:5d}  |cmd-des|={np.linalg.norm(qdot_cmd-qdot_des):.3f}")
            # pacing
            el = time.perf_counter() - t0
            if el < args.dt:
                time.sleep(args.dt - el)
    except KeyboardInterrupt:
        print("\n[loop] interrupted.")
    finally:
        if args.backend == "real" and hasattr(env, "hold"):
            env.hold()

    if args.log:
        np.savez(args.log,
                 qdot_des=np.array(log_des), qdot_safe=np.array(log_safe),
                 q_meas=np.array(log_qmeas), q_setpoint=np.array(log_set),
                 dt=args.dt)
        print(f"[log] wrote {args.log} ({len(log_des)} steps)")

    d = np.asarray(deflections) if deflections else np.array([0.0])
    print("\n=== report ===")
    print(f"  steps:             {len(d)}")
    print(f"  brain:             {args.brain}   accel_max={args.accel_max} rad/s^2")
    print(f"  rate:              {1/args.dt:.0f} Hz")
    print(f"  |cmd-des| median:  {np.median(d):.4f}")
    print(f"  |cmd-des| max:     {d.max():.4f}")
    print(f"  final q:           {np.round(env.get_joint_state(),3)}")


@jax.tree_util.register_static
class _HomingConfig(OSCBFVelocityConfig):
    """Relaxed filter for HOMING ONLY: joint limits + table.

    The full filter's reduced-model self-collision and base barriers are
    conservative and can mark a physically-safe tucked HOME pose as a small
    (~cm) violation, which blocks homing. HOME is known-safe (measured at rest),
    so we home under limits + table only, then the main loop re-imposes the
    full filter.
    """
    def __init__(self, robot, qdot_max=0.3, table_z=0.0, table_margin=0.05):
        self.q_min = np.asarray(robot.joint_lower_limits)
        self.q_max = np.asarray(robot.joint_upper_limits)
        self.table_z = float(table_z) + float(table_margin)
        super().__init__(robot)
        self.u_min = -qdot_max * np.ones(self.num_joints)
        self.u_max =  qdot_max * np.ones(self.num_joints)

    def h_1(self, z, **kwargs):
        q = z[: self.num_joints]
        dense = self.robot.link_collision_data(q)
        h_table = dense[:, 2] - dense[:, 3] - self.table_z
        h_joint = jnp.concatenate([jnp.asarray(self.q_max) - q,
                                   q - jnp.asarray(self.q_min)])
        return jnp.concatenate([h_joint, h_table])

    def alpha(self, h):
        return 10.0 * h


def _go_home(env, robot, qdot_max, dt, home=HOME_POSE, kp=0.8, max_steps=2400,
             tol=0.03):
    """Ease to HOME under a RELAXED (limits + table) filter, then re-anchor."""
    import time
    print(f"[home] easing to HOME under relaxed filter (limits+table)...")
    home_cbf = CBF.from_config(_HomingConfig(robot, qdot_max=qdot_max))
    _ = np.asarray(home_cbf.safety_filter(jnp.asarray(home), jnp.zeros(6)))  # JIT
    if hasattr(env, "reset_setpoint"):
        env.reset_setpoint()
    brain = joint_space_p_controller(home, kp=kp, qdot_clip=qdot_max)
    step = 0
    while step < max_steps:
        q = np.asarray(env.get_joint_state(), float)
        if np.max(np.abs(home - q)) < tol:
            break
        qdot_safe = np.asarray(home_cbf.safety_filter(q, np.asarray(brain(q), float)),
                               float)
        env.apply_control(qdot_safe)
        time.sleep(dt)
        step += 1
    if hasattr(env, "reset_setpoint"):
        env.reset_setpoint()
    err = float(np.max(np.abs(home - np.asarray(env.get_joint_state(), float))))
    if err < tol:
        print(f"[home] reached HOME (max err {err:.3f} rad) in {step} steps.")
    else:
        print(f"[home] WARNING: stopped {err:.3f} rad short after {step} steps.")


if __name__ == "__main__":
    main()
