"""Sinusoidal safe policy + OSCBF, single arm with an obstacle BOX.

Faithful single-arm port of piper_safe_policy.py (dual-arm Genesis demo):
  * Barriers: joint limits + sphere-vs-box ONLY (no table, no self-collision),
    matching DualPiperConfig exactly (minus the second arm + inter-arm terms).
  * Obstacle box at (-0.30, 0, 0.20), half-extents (0.20, 0.20, 0.20),
    inflated internally by box_margin (matches the dual-arm config).
  * alpha = 15 h, identity objective by default (P = I, like the dual-arm).
  * Sinusoidal safe policy around HOME = [0, 1.5, -1.5, 0, 0, 0].

Switchable sim/real via the same plug. In sim, the box is drawn in PyBullet
as a visual landmark.

    python -m oscbf.sim_to_real.run_filtered_box_self_ext_col_v3 --backend sim
    python -m oscbf.sim_to_real.run_filtered_box_self_ext_col_v3 --backend sim --no_filter
    python -m oscbf.sim_to_real.run_filtered_box_self_ext_col_v3 --backend sim --objective identity --log box.npz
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


# Match piper_safe_policy.py exactly
HOME_POSE = np.array([0.0, 1.5, -1.5, 0.0, 0.0, 0.0])
BOX_OBSTACLES = [
    ((-0.30, 0.00, 0.20), (0.20, 0.20, 0.20)),   # (center, half-extents)
]

# Sinusoidal safe-policy parameters (identical to piper_safe_policy.py)
SAFE_AMP  = np.array([0.20, 0.15, 0.15, 0.30, 0.25, 0.30])  # rad
SAFE_FREQ = np.array([0.20, 0.15, 0.18, 0.30, 0.25, 0.22])  # Hz
PHASE     = np.zeros(6)
K_TRACK   = 1.2
QDOT_LIMIT = 0.5


# ----------------------------------------------------------- the CBF config
@jax.tree_util.register_static
class PiperBoxVelocityConfig(OSCBFVelocityConfig):
    """Joint limits + sphere-vs-box ONLY (faithful to DualPiperConfig, single arm)."""

    def __init__(self, robot, box_obstacles, box_margin=0.02,
                 qdot_max=1.0, objective="task"):
        self.q_min = np.asarray(robot.joint_lower_limits)
        self.q_max = np.asarray(robot.joint_upper_limits)
        centers = np.asarray([c for c, _ in box_obstacles], dtype=np.float64)
        halfs   = np.asarray([h for _, h in box_obstacles], dtype=np.float64) + box_margin
        self.box_centers = tuple(map(tuple, centers))
        self.box_halfs   = tuple(map(tuple, halfs))
        super().__init__(robot, objective=objective)
        self.u_min = -qdot_max * np.ones(self.num_joints)
        self.u_max =  qdot_max * np.ones(self.num_joints)

    def h_1(self, z, **kwargs):
        q = z[: self.num_joints]

        # ---- joint limits ----
        h_joint = jnp.concatenate([jnp.asarray(self.q_max) - q,
                                   q - jnp.asarray(self.q_min)])

        # ---- sphere-vs-box (dense collision spheres vs each box) ----
        col = self.robot.link_collision_data(q)     # (K, 4) xyz + radius
        p = col[:, :3]
        r = col[:, 3]

        def sphere_to_box(p, r, c, h):
            delta = p - c
            clamped = jnp.clip(delta, -h, h)
            closest = c + clamped
            return jnp.linalg.norm(p - closest, axis=-1) - r

        box_h_list = []
        for center, half in zip(self.box_centers, self.box_halfs):
            cj = jnp.asarray(center); hj = jnp.asarray(half)
            box_h_list.append(sphere_to_box(p, r, cj, hj))
        boxes_h = jnp.concatenate(box_h_list)

        return jnp.concatenate([h_joint, boxes_h])

    def alpha(self, h):
        return 15.0 * h          # match the dual-arm demo


# --------------------------------------------------- the sinusoidal brain
def sinusoidal_policy(home_pose, dt=0.01, qdot_clip=QDOT_LIMIT):
    """Sinusoidal joint-space tracking around home_pose (matches safe_policy)."""
    t = 0.0
    def compute_nominal(q):
        nonlocal t
        omega = 2.0 * np.pi * SAFE_FREQ
        q_target = home_pose + SAFE_AMP * np.sin(omega * t + PHASE)
        qdot = K_TRACK * (q_target - np.asarray(q, float))
        t += dt
        return np.clip(qdot, -qdot_clip, qdot_clip)
    return compute_nominal


def _add_box_to_sim(env, box_obstacles):
    """Draw the obstacle box in the PyBullet scene as a visual landmark."""
    p = env.p
    for center, half in box_obstacles:
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=list(half),
                                  rgbaColor=[0.85, 0.15, 0.15, 0.6])
        # collision shape optional; keep it non-colliding (visual landmark),
        # the CBF is what enforces avoidance, matching the Genesis demo intent
        p.createMultiBody(baseMass=0, baseVisualShapeIndex=vis,
                          basePosition=list(center))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["sim", "real"], default="sim")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--qdot_max", type=float, default=1.0,
                    help="CBF velocity ceiling (rad/s)")
    ap.add_argument("--no_filter", action="store_true",
                    help="bypass the filter (parity / obstacle-hit check)")
    ap.add_argument("--log", default=None)
    ap.add_argument("--active_thresh", type=float, default=0.01)
    ap.add_argument("--objective", choices=["task", "identity"], default="identity",
                    help="QP objective (default identity, like the dual-arm demo)")
    args = ap.parse_args()

    print("loading Piper + building OSCBF (joint limits + box)...")
    robot = load_piper(with_collision=True)
    cbf = CBF.from_config(PiperBoxVelocityConfig(
        robot, BOX_OBSTACLES, qdot_max=args.qdot_max, objective=args.objective))
    print(f"warming up safety_filter (JIT)... [objective={args.objective}]")
    _ = np.asarray(cbf.safety_filter(jnp.asarray(HOME_POSE), jnp.zeros(6)))

    if args.backend == "real":
        print("\n" + "!" * 64)
        print("!! REAL backend, SINUSOIDAL brain, box-avoidance filter.")
        print("!! NOTE: the box is a virtual obstacle - make sure the REAL")
        print("!! workspace matches, or the arm will avoid empty air.")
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
        try:
            input("\n*** SINUSOIDAL motion will start. Enter (Ctrl-C aborts)... ")
        except KeyboardInterrupt:
            print("\naborted; holding."); env.hold(); return
    else:
        env = make_env("sim", qdot_max=args.qdot_max, dt=args.dt, gui=True,
                       q_init=tuple(HOME_POSE))
        _add_box_to_sim(env, BOX_OBSTACLES)

    brain = sinusoidal_policy(HOME_POSE, dt=args.dt, qdot_clip=QDOT_LIMIT)

    deflections = []
    log_des, log_safe, log_qmeas, log_setpoint = [], [], [], []
    import time

    print(f"[loop] starting dt={args.dt} ({1/args.dt:.0f} Hz) "
          f"{'NO FILTER' if args.no_filter else 'filtered'} steps={args.steps}")
    for step in range(args.steps):
        t0 = time.perf_counter()
        q = np.asarray(env.get_joint_state(), float)
        qdot_des = np.asarray(brain(q), float)
        if args.no_filter:
            qdot_cmd = np.clip(qdot_des, -args.qdot_max, args.qdot_max)
        else:
            qdot_cmd = np.asarray(cbf.safety_filter(q, qdot_des), float)
        env.apply_control(qdot_cmd)
        if args.backend != "real":
            env.step()

        deflections.append(float(np.linalg.norm(qdot_cmd - qdot_des)))
        if args.log:
            log_des.append(qdot_des.copy())
            log_safe.append(qdot_cmd.copy())
            log_qmeas.append(q.copy())
            sp = getattr(env, "_q_setpoint", None)
            log_setpoint.append(np.asarray(sp, float).copy() if sp is not None
                                else q.copy())
        if step % 200 == 0:
            print(f"  step {step:5d}  |cmd-des|={np.linalg.norm(qdot_cmd-qdot_des):.4f}")
        el = time.perf_counter() - t0
        if args.backend == "real" and el < args.dt:
            time.sleep(args.dt - el)

    if args.backend == "real" and hasattr(env, "hold"):
        env.hold()

    if args.log:
        np.savez(args.log, qdot_des=np.array(log_des), qdot_safe=np.array(log_safe),
                 q_meas=np.array(log_qmeas), q_setpoint=np.array(log_setpoint), dt=args.dt)
        print(f"[log] wrote {args.log}  ({len(log_des)} steps)")

    d = np.asarray(deflections)
    thr = args.active_thresh
    active = (d > thr).mean() * 100
    idle = (d <= thr).mean() * 100
    print("\n=== filter intervention report ===")
    print(f"  objective:              {args.objective}")
    print(f"  filter:                 {'OFF' if args.no_filter else 'ON'}")
    print(f"  steps:                  {len(d)}")
    print(f"  filter active (>{thr:g}):  {active:.1f}% of steps")
    print(f"  ~pass-through (<= {thr:g}): {idle:.1f}% of steps")
    print(f"  deflection median:      {np.median(d):.4f} rad/s")
    print(f"  deflection max:         {d.max():.4f} rad/s")
    print(f"  final q:                {np.round(env.get_joint_state(), 3)}")


if __name__ == "__main__":
    main()
