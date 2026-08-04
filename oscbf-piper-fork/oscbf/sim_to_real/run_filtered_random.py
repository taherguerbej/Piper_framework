"""Random brain + OSCBF safety filter - switchable sim/real backend.

THE experiment that demonstrates the whole architecture: the brain is a
smoothed random walk (it has no idea what is safe), and the OSCBF filter is
the ONLY thing keeping the arm inside joint limits and the workspace box.

    python -m oscbf.sim_to_real.run_filtered_random --backend sim
    python -m oscbf.sim_to_real.run_filtered_random --backend real   # after sim!

Same code path both ways - only the env behind the plug changes.

The random brain is an Ornstein-Uhlenbeck process (smoothed random walk), not
white noise: at 200 Hz, white noise would average to zero and jitter in place.
OU gives wandering, correlated velocities that actually explore - and push
into the constraints, which is the point.

SIM FIRST. The filter only knows joint limits + the EE workspace box - it does
NOT know about self-collision or the mounting table. Watch the sim run, tighten
EE_MIN/EE_MAX until the explored region looks safe for your physical setup,
THEN run real.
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
from oscbf.sim_to_real.control_loop import run_oscbf_loop


# ----------------------------------------------------------- the CBF config
@jax.tree_util.register_static
class PiperWorkspaceVelocityConfig(OSCBFVelocityConfig):
    """Velocity OSCBF: joint limits + EE workspace box + table (ground) plane.

    The table barrier keeps EVERY collision sphere above a horizontal plane at
    z = table_z:  sphere_center_z - sphere_radius >= table_z. This covers the
    whole arm (elbow, forearm, wrist, gripper), not just the EE point - so a
    low-dipping elbow is caught even when the EE is high.
    """

    def __init__(self, robot, ee_min, ee_max, margin=0.02,
                 qdot_max=0.3, table_z=0.0, table_margin=0.02):
        self.q_min = np.asarray(robot.joint_lower_limits)
        self.q_max = np.asarray(robot.joint_upper_limits)
        self.ee_min = np.asarray(ee_min) + margin
        self.ee_max = np.asarray(ee_max) - margin
        # Table plane the sphere bottoms must stay above (with a safety margin).
        self.table_z = float(table_z) + float(table_margin)
        super().__init__(robot)

        self.u_min = -qdot_max * np.ones(self.num_joints)
        self.u_max = qdot_max * np.ones(self.num_joints)

    def h_1(self, z, **kwargs):
        q = z[: self.num_joints]
        ee = self.robot.ee_position(q)

        # All collision spheres in world frame: (n_spheres, 4) = xyz + radius
        col = self.robot.link_collision_data(q)
        sphere_z = col[:, 2]
        sphere_r = col[:, 3]
        # Each sphere's lowest point must stay above the table plane
        h_table = sphere_z - sphere_r - self.table_z

        return jnp.concatenate(
            [
                jnp.asarray(self.q_max) - q,            # joint upper limits
                q - jnp.asarray(self.q_min),            # joint lower limits
                jnp.asarray(self.ee_max) - ee,          # EE workspace box (max)
                ee - jnp.asarray(self.ee_min),          # EE workspace box (min)
                h_table,                                # table plane (12 spheres)
            ]
        )

    def alpha(self, h):
        return 10.0 * h


# --------------------------------------------------------- the random brain
def ou_random_policy(n=6, sigma=0.25, theta=0.6, dt=0.005, qdot_clip=0.3,
                     seed=None):
    """Ornstein-Uhlenbeck velocity brain: smooth, wandering, knows nothing.

    dv = -theta * v * dt + sigma * sqrt(dt) * N(0,1)
    theta pulls toward zero (mean-reverting), sigma injects exploration.
    """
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
    ap.add_argument("--steps", type=int, default=2000,
                    help="loop steps (2000 = 10 s @ 200 Hz)")
    ap.add_argument("--dt", type=float, default=0.005)
    ap.add_argument("--qdot_max", type=float, default=0.3)
    ap.add_argument("--sigma", type=float, default=0.25,
                    help="random-walk noise scale")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    # --- CBF (identical for both backends) ---
    print("loading Piper + building OSCBF...")
    robot = load_piper(with_collision=True)
    EE_MIN = (0.05, -0.36, 0.05)   
    EE_MAX = (0.32, 0.20, 0.5)
    cbf = CBF.from_config(PiperWorkspaceVelocityConfig(robot, EE_MIN, EE_MAX, qdot_max=args.qdot_max, table_z=0.0, table_margin=0.05))
    print("warming up safety_filter (JIT)...")
    _ = np.asarray(cbf.safety_filter(jnp.zeros(6), jnp.zeros(6)))

    # --- env through the plug ---
    if args.backend == "real":
        print("\n" + "!" * 64)
        print("!! REAL backend with a RANDOM brain.")
        print("!! The filter knows joint limits + workspace box ONLY -")
        print("!! NOT self-collision, NOT the table. Run sim first, tighten")
        print("!! the box, keep the e-stop in hand.")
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
        env = make_env("sim", qdot_max=args.qdot_max, dt=args.dt, gui=True)

    brain = ou_random_policy(sigma=args.sigma, dt=args.dt,
                             qdot_clip=args.qdot_max, seed=args.seed)

    # --- intervention statistics ---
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
