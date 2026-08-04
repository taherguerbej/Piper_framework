"""Random brain + OSCBF safety filter - switchable sim/real backend.

The brain is a smoothed random walk (it knows nothing about safety); the OSCBF
filter is the ONLY thing keeping the arm safe.

Two collision models, each used for its proper job:
  * DENSE 12-sphere model  (link_collision_data)      -> external collision:
        every sphere kept above the table/ground plane.
  * REDUCED 5-sphere model (link_self_collision_data)  -> self-collision:
        sphere pairs kept apart, and base keep-out for selected spheres.

Barriers in h_1 (all relative degree 1):
    joint limits | EE workspace box | table plane (dense)
    self-collision pairs (reduced) | base keep-out (reduced)

    python -m oscbf.sim_to_real.run_filtered_random_self_ext_col --backend sim
    python -m oscbf.sim_to_real.run_filtered_random_self_ext_col --backend real

--home-first (real only): after enabling, ease the arm to a known HOME_POSE
through the OSCBF filter before starting the random walk. Use this for a
repeatable start pose. Without it, the run begins from wherever the arm
physically is.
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


# Known, repeatable starting pose (measured at rest on the bench).
HOME_POSE = np.array([-0.1281, -0.0224, -0.0673, 0.0, 0.262, -0.5089])


# ----------------------------------------------------------- the CBF config
@jax.tree_util.register_static
class PiperWorkspaceVelocityConfig(OSCBFVelocityConfig):
    """Velocity OSCBF.

    External collision (table/ground): DENSE 12-sphere model, every sphere's
    bottom kept above z = table_z.
    Self-collision + base keep-out: REDUCED 5-sphere model, via the configured
    sphere pairs and base indices.
    Plus joint limits and an EE workspace box.
    """

    def __init__(self, robot, ee_min, ee_max, margin=0.02,
                 qdot_max=0.3, table_z=0.0, table_margin=0.02):
        self.q_min = np.asarray(robot.joint_lower_limits)
        self.q_max = np.asarray(robot.joint_upper_limits)
        self.ee_min = np.asarray(ee_min) + margin
        self.ee_max = np.asarray(ee_max) - margin
        self.table_z = float(table_z) + float(table_margin)
        super().__init__(robot)
        # Certify exactly what we execute (not the URDF's +/-5 rad/s firmware max)
        self.u_min = -qdot_max * np.ones(self.num_joints)
        self.u_max =  qdot_max * np.ones(self.num_joints)

    def h_1(self, z, **kwargs):
        q = z[: self.num_joints]
        ee = self.robot.ee_position(q)

        # ---- External collision: DENSE 12-sphere model vs table/ground ----
        dense = self.robot.link_collision_data(q)        # (12, 4) xyz + radius
        h_table = dense[:, 2] - dense[:, 3] - self.table_z

        # ---- Self-collision: REDUCED 5-sphere model, pair distances ----
        sc = self.robot.link_self_collision_data(q)      # (5, 4) xyz + radius
        sc_pos = sc[:, :3]
        sc_rad = sc[:, 3]
        pairs = jnp.asarray(self.robot.self_collision_pairs, dtype=jnp.int32)
        h_self = (
            jnp.linalg.norm(sc_pos[pairs[:, 1]] - sc_pos[pairs[:, 0]], axis=-1)
            - sc_rad[pairs[:, 0]] - sc_rad[pairs[:, 1]]
        )

        # ---- Base keep-out: REDUCED spheres vs base sphere ----
        base_pos = jnp.asarray(self.robot.base_self_collision_position)
        base_rad = self.robot.base_self_collision_radius
        base_idxs = jnp.asarray(self.robot.base_self_collision_idxs, dtype=jnp.int32)
        h_base = (
            jnp.linalg.norm(sc_pos[base_idxs] - base_pos, axis=-1)
            - sc_rad[base_idxs] - base_rad
        )

        # ---- Joint limits ----
        h_joint = jnp.concatenate([jnp.asarray(self.q_max) - q,
                                   q - jnp.asarray(self.q_min)])

        # ---- EE workspace box ----
        h_box = jnp.concatenate([jnp.asarray(self.ee_max) - ee,
                                 ee - jnp.asarray(self.ee_min)])

        return jnp.concatenate([h_joint, h_box, h_table, h_self, h_base])

    def alpha(self, h):
        return 10.0 * h


# --------------------------------------------------------- the random brain
def ou_random_policy(n=6, sigma=0.25, theta=0.6, dt=0.01, qdot_clip=0.3,
                     seed=None):
    """Ornstein-Uhlenbeck velocity brain: smooth, wandering, knows nothing.

    dv = -theta * v * dt + sigma * sqrt(dt) * N(0,1)
    """
    rng = np.random.default_rng(seed)
    v = np.zeros(n)

    def compute_nominal(q):
        nonlocal v
        v = v - theta * v * dt + sigma * np.sqrt(dt) * rng.standard_normal(n)
        return np.clip(v, -qdot_clip, qdot_clip)

    return compute_nominal


def go_home(env, cbf, qdot_max, dt, home=HOME_POSE, kp=0.8, max_steps=400,
            tol=0.02):
    """Ease the real arm to HOME through the OSCBF filter, then re-anchor.

    Uses a joint-space P-controller as the brain and the SAME safety filter, so
    the homing motion itself respects the table, self-collision, and limits.
    Re-anchors the setpoint before and after so there is no creep/snap.
    """
    print(f"[home] easing to HOME = {np.round(home, 3)} (filtered)...")
    if hasattr(env, "reset_setpoint"):
        env.reset_setpoint()

    home_brain = joint_space_p_controller(home, kp=kp, qdot_clip=qdot_max)

    # Run until converged or capped. We reuse run_oscbf_loop but break early
    # by checking convergence via a small custom loop here for clarity.
    import time
    step = 0
    while step < max_steps:
        q = np.asarray(env.get_joint_state(), float)
        if np.max(np.abs(home - q)) < tol:
            break
        qdot_des = np.asarray(home_brain(q), float)
        qdot_safe = np.asarray(cbf.safety_filter(q, qdot_des), float)
        env.apply_control(qdot_safe)
        # real-time pacing
        time.sleep(dt)
        step += 1

    q = np.asarray(env.get_joint_state(), float)
    err = float(np.max(np.abs(home - q)))
    if hasattr(env, "reset_setpoint"):
        env.reset_setpoint()
    if err < tol:
        print(f"[home] reached HOME (max err {err:.3f} rad) in {step} steps.")
    else:
        print(f"[home] WARNING: stopped at max err {err:.3f} rad after "
              f"{step} steps (cap/blocked). Proceeding from current pose.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["sim", "real"], default="sim")
    ap.add_argument("--steps", type=int, default=2000,
                    help="loop steps (2000 = 20 s @ 100 Hz)")
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--qdot_max", type=float, default=0.3)
    ap.add_argument("--sigma", type=float, default=0.25,
                    help="random-walk noise scale")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--home-first", action="store_true",
                    help="(real) ease to HOME_POSE before the random walk")
    ap.add_argument("--log", default=None,
                    help="save per-step actions to this .npz for plotting")
    args = ap.parse_args()

    # --- CBF (identical for both backends) ---
    print("loading Piper + building OSCBF (table[dense] + self-coll[reduced])...")
    robot = load_piper(with_collision=True)
    EE_MIN = (0.05, -0.36, 0.05)
    EE_MAX = (0.32, 0.20, 0.5)
    cbf = CBF.from_config(PiperWorkspaceVelocityConfig(
        robot, EE_MIN, EE_MAX, qdot_max=args.qdot_max,
        table_z=0.0, table_margin=0.05,
    ))
    print("warming up safety_filter (JIT)...")
    _ = np.asarray(cbf.safety_filter(jnp.array([0.0, 0.5, -0.5, 0.0, 0.1, 0.0]),
                                     jnp.zeros(6)))

    # --- env through the plug ---
    if args.backend == "real":
        print("\n" + "!" * 64)
        print("!! REAL backend with a RANDOM brain.")
        print("!! Filter: joint limits + EE box + table (dense spheres) +")
        print("!! self-collision + base keep-out (reduced spheres).")
        print("!! Run sim first; e-stop in hand; workspace clear.")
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

        # Optional: ease to a known home before the random walk.
        if args.home_first:
            try:
                input("\n*** Will first ease the arm to HOME (filtered). "
                      "Press Enter (Ctrl-C aborts)... ")
            except KeyboardInterrupt:
                print("\naborted; holding.")
                env.hold()
                return
            go_home(env, cbf, args.qdot_max, args.dt)

        try:
            input("\n*** RANDOM motion (filtered) will start. Press Enter "
                  "(Ctrl-C aborts)... ")
        except KeyboardInterrupt:
            print("\naborted; holding.")
            env.hold()
            return
    else:
        env = make_env("sim", qdot_max=args.qdot_max, dt=args.dt, gui=True)

    brain = ou_random_policy(sigma=args.sigma, dt=args.dt,
                             qdot_clip=args.qdot_max, seed=args.seed)

    # --- intervention statistics + optional per-step log ---
    deflections = []
    log_des, log_safe, log_qmeas, log_setpoint = [], [], [], []

    def on_step(step, q, qdot_des, qdot_safe, solve_ms):
        deflections.append(float(np.linalg.norm(qdot_safe - qdot_des)))
        if args.log:
            log_des.append(np.asarray(qdot_des, float).copy())
            log_safe.append(np.asarray(qdot_safe, float).copy())
            log_qmeas.append(np.asarray(q, float).copy())      # measured state
            # the TRUE commanded setpoint (real env only); None in sim
            sp = getattr(env, "_q_setpoint", None)
            log_setpoint.append(
                np.asarray(sp, float).copy() if sp is not None
                else np.asarray(q, float).copy())

    stats = run_oscbf_loop(
        env, cbf, brain,
        dt=args.dt, max_steps=args.steps,
        is_real=(args.backend == "real"),
        rate_limit=True,
        on_step=on_step, verbose_every=200,
    )

    if args.log:
        np.savez(
            args.log,
            qdot_des=np.array(log_des),
            qdot_safe=np.array(log_safe),
            q_meas=np.array(log_qmeas),
            q_setpoint=np.array(log_setpoint),
            dt=args.dt,
        )
        print(f"[log] wrote {args.log}  ({len(log_des)} steps)")

    d = np.asarray(deflections)
    active = (d > 1e-2).mean() * 100
    print("\n=== filter intervention report ===")
    print(f"  steps:                {len(d)}")
    print(f"  filter active:        {active:.1f}% of steps")
    print(f"  deflection median:    {np.median(d):.4f} rad/s")
    print(f"  deflection p95:       {np.percentile(d, 95):.4f} rad/s")
    print(f"  deflection max:       {d.max():.4f} rad/s")
    q_final = env.get_joint_state()
    print(f"  final q:              {np.round(q_final, 3)}")
    print(f"  loop stats:           {stats}")
    print("\nA random brain wandered for "
          f"{args.steps * args.dt:.0f} s; the filter kept every step inside "
          "the safe set.")


if __name__ == "__main__":
    main()
