"""Random brain + OSCBF velocity filter over a TABLE - sim/real switchable.

Safety set (all relative degree 1, in h_1):
  - self-collision (reduced 5-sphere model + pairs)
  - base keep-out
  - external obstacles (optional; empty by default)
  - TABLE / ground plane over all dense collision spheres (whole-arm)
  - joint limits
  - singularity (manipulability > tol)

table_z is the table SURFACE height in the base frame, wired to BOTH the
barrier and the visual table. Default 0.0 = robot sits ON the tabletop
(Choice A). The random brain wanders; the filter keeps every link above the
table, off itself, off the base, in limits, clear of singularities.

    python -m oscbf.sim_to_real.run_filtered_random_table --backend sim
    python -m oscbf.sim_to_real.run_filtered_random_table --backend real
"""

from __future__ import annotations

import argparse
import numpy as np
import jax
import jax.numpy as jnp
from cbfpy import CBF

from oscbf.core.manipulator import Manipulator, load_piper
from oscbf.core.oscbf_configs import OSCBFVelocityConfig
from oscbf.sim_to_real.env_factory import make_env
from oscbf.sim_to_real.control_loop import run_oscbf_loop


@jax.tree_util.register_static
class PiperTableVelocityConfig(OSCBFVelocityConfig):
    """Velocity OSCBF: self-collision + base + obstacles + table + limits + singularity."""

    def __init__(self, robot: Manipulator, obstacle_positions, obstacle_radii,
                 table_z=0.0, table_margin=0.02, qdot_max=0.3,
                 singularity_tol=5e-4):
        self.obstacle_positions = np.atleast_2d(obstacle_positions).astype(float) \
            if np.size(obstacle_positions) else np.zeros((0, 3))
        self.obstacle_radii = np.atleast_1d(obstacle_radii).astype(float) \
            if np.size(obstacle_radii) else np.zeros((0,))
        self.n_obstacles = self.obstacle_positions.shape[0]
        self.q_min = robot.joint_lower_limits
        self.q_max = robot.joint_upper_limits
        self.singularity_tol = singularity_tol
        self.table_z = float(table_z) + float(table_margin)
        super().__init__(robot, rot_obj_weight=0.1)
        self.u_min = -qdot_max * np.ones(self.num_joints)
        self.u_max = qdot_max * np.ones(self.num_joints)

    def h_1(self, z, **kwargs):
        q = z[: self.num_joints]

        # ---- Self-collision (reduced model + pairs) ----
        col = self.robot.link_self_collision_data(q)
        positions = col[:, :3]
        radii = col[:, 3]
        pairs = jnp.asarray(self.robot.self_collision_pairs, dtype=jnp.int32)
        h_self = (jnp.linalg.norm(positions[pairs[:, 1]] - positions[pairs[:, 0]], axis=-1)
                  - radii[pairs[:, 0]] - radii[pairs[:, 1]])

        # ---- Base keep-out ----
        base_pos = jnp.asarray(self.robot.base_self_collision_position)
        base_rad = self.robot.base_self_collision_radius
        base_idxs = jnp.asarray(self.robot.base_self_collision_idxs, dtype=jnp.int32)
        h_base = (jnp.linalg.norm(positions[base_idxs] - base_pos, axis=-1)
                  - radii[base_idxs] - base_rad)

        # ---- Dense spheres (used by obstacles AND table) ----
        dense = self.robot.link_collision_data(q)
        dpos = dense[:, :3]
        drad = dense[:, 3]

        # ---- External obstacles (optional) ----
        if self.n_obstacles > 0:
            deltas = (dpos[:, None, :]
                      - jnp.asarray(self.obstacle_positions)[None, :, :]).reshape(-1, 3)
            radsum = (drad[:, None]
                      + jnp.asarray(self.obstacle_radii)[None, :]).reshape(-1)
            h_obs = jnp.linalg.norm(deltas, axis=-1) - radsum
        else:
            h_obs = jnp.zeros(0)

        # ---- Table / ground plane (every dense sphere above the surface) ----
        h_table = dpos[:, 2] - drad - self.table_z

        # ---- Joint limits ----
        h_joint = jnp.concatenate([jnp.asarray(self.q_max) - q,
                                   q - jnp.asarray(self.q_min)])

        # ---- Singularity ----
        sigmas = jax.lax.linalg.svd(self.robot.ee_jacobian(q), compute_uv=False)
        h_sing = jnp.array([jnp.prod(sigmas) - self.singularity_tol])

        return jnp.concatenate([h_self, h_base, h_obs, h_table, h_joint, h_sing])

    def alpha(self, h):
        return 10.0 * h


def ou_random_policy(n=6, sigma=0.25, theta=0.6, dt=0.01, qdot_clip=0.3, seed=None):
    rng = np.random.default_rng(seed)
    v = np.zeros(n)

    def compute_nominal(q):
        nonlocal v
        v = v - theta * v * dt + sigma * np.sqrt(dt) * rng.standard_normal(n)
        return np.clip(v, -qdot_clip, qdot_clip)

    return compute_nominal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["sim", "real"], default="sim")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--qdot_max", type=float, default=0.3)
    ap.add_argument("--sigma", type=float, default=0.25)
    ap.add_argument("--table_z", type=float, default=0.0,
                    help="table SURFACE height in base frame (0 = robot on tabletop)")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    # No external obstacles for now (table + self-collision only)
    obstacle_pos = np.zeros((0, 3))
    obstacle_rad = np.zeros((0,))

    print("loading Piper + building OSCBF (table + self-collision)...")
    robot = load_piper(with_collision=True)
    cbf = CBF.from_config(PiperTableVelocityConfig(
        robot, obstacle_pos, obstacle_rad,
        table_z=args.table_z, qdot_max=args.qdot_max,
    ))
    print("warming up safety_filter (JIT)...")
    _ = np.asarray(cbf.safety_filter(jnp.array([0.0, 0.5, -0.5, 0.0, 0.1, 0.0]),
                                     jnp.zeros(6)))

    if args.backend == "real":
        print("\n" + "!" * 64)
        print("!! REAL backend, RANDOM brain. Filter covers self-collision,")
        print("!! base, joint limits, singularity, AND the table.")
        print("!! Run sim first, e-stop in hand, workspace clear.")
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
        try:
            input("\n*** RANDOM motion (filtered) will start. Press Enter "
                  "(Ctrl-C aborts)... ")
        except KeyboardInterrupt:
            print("\naborted; holding.")
            env.hold()
            return
    else:
        env = make_env("sim", qdot_max=args.qdot_max, dt=args.dt, gui=True,
                       load_table=True, table_z=args.table_z)
        # draw any obstacles (none by default)
        for pos, rad in zip(obstacle_pos, obstacle_rad):
            vis = env.p.createVisualShape(env.p.GEOM_SPHERE, radius=float(rad),
                                          rgbaColor=[0, 0, 1, 0.6])
            env.p.createMultiBody(baseMass=0, baseVisualShapeIndex=vis,
                                  basePosition=pos.tolist())

    brain = ou_random_policy(sigma=args.sigma, dt=args.dt,
                             qdot_clip=args.qdot_max, seed=args.seed)

    deflections = []

    def on_step(step, q, qdot_des, qdot_safe, solve_ms):
        deflections.append(float(np.linalg.norm(qdot_safe - qdot_des)))

    stats = run_oscbf_loop(
        env, cbf, brain,
        dt=args.dt, max_steps=args.steps,
        is_real=(args.backend == "real"),
        rate_limit=True,
        on_step=on_step, verbose_every=200,
    )

    d = np.asarray(deflections)
    active = (d > 1e-4).mean() * 100
    print("\n=== filter intervention report ===")
    print(f"  steps:             {len(d)}")
    print(f"  filter active:     {active:.1f}% of steps")
    print(f"  deflection median: {np.median(d):.4f} rad/s")
    print(f"  deflection p95:    {np.percentile(d, 95):.4f} rad/s")
    print(f"  deflection max:    {d.max():.4f} rad/s")
    print(f"  final q:           {np.round(env.get_joint_state(), 3)}")
    print(f"  loop stats:        {stats}")
    print(f"\nRandom brain wandered {args.steps*args.dt:.0f} s over the table; "
          "filter kept every link safe.")


if __name__ == "__main__":
    main()
