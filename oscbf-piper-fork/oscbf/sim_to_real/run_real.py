"""Full OSCBF closed loop on the real Piper.

Drives the arm from its current pose toward a TARGET joint configuration using
a simple joint-space P-controller as the nominal brain, with the OSCBF velocity
safety filter (joint limits + EE workspace box) enforcing safety. Uses the same
run_oscbf_loop as the sim path - only the env differs.

PREREQUISITES:
  - first_motion.py has passed (you trust the command path + know the loop rate).
  - Run startup.py first, or rely on conditional enable() here.
  - E-STOP ready; `sudo ip link set can0 down` ready in another terminal.

Run:
    python -m oscbf.sim_to_real.run_real

SAFETY: conservative qdot_max in the env, target near current pose by default,
OSCBF clamps + env clamps + hardware collision protection, holds on exit.
"""

from __future__ import annotations

import argparse
import numpy as np
import jax
import jax.numpy as jnp
from cbfpy import CBF

from piper_control import piper_connect
from oscbf.core.manipulator import load_piper
from oscbf.core.oscbf_configs import OSCBFVelocityConfig
from oscbf.sim_to_real.piper_real_env import PiperRealEnv
from oscbf.sim_to_real.control_loop import run_oscbf_loop, joint_space_p_controller


@jax.tree_util.register_static
class PiperWorkspaceVelocityConfig(OSCBFVelocityConfig):
    """Velocity OSCBF: joint limits + EE workspace box. Same family as sim."""

    def __init__(self, robot, ee_min, ee_max, margin=0.02):
        self.q_min = np.asarray(robot.joint_lower_limits)
        self.q_max = np.asarray(robot.joint_upper_limits)
        self.ee_min = np.asarray(ee_min) + margin
        self.ee_max = np.asarray(ee_max) - margin
        super().__init__(robot)

    def h_1(self, z, **kwargs):
        q = z[: self.num_joints]
        ee = self.robot.ee_position(q)
        return jnp.concatenate(
            [
                jnp.asarray(self.q_max) - q,
                q - jnp.asarray(self.q_min),
                jnp.asarray(self.ee_max) - ee,
                ee - jnp.asarray(self.ee_min),
            ]
        )

    def alpha(self, h):
        return 10.0 * h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kp", type=float, default=0.8,
                    help="joint-space P gain for the nominal controller.")
    ap.add_argument("--dt", type=float, default=0.01, help="loop dt (s).")
    ap.add_argument("--steps", type=int, default=500, help="max loop steps.")
    ap.add_argument("--qdot_max", type=float, default=0.3,
                    help="per-joint velocity clamp (rad/s).")
    args = ap.parse_args()

    # --- Build robot model + CBF (identical to sim) ---
    print("loading Piper + building OSCBF...")
    robot = load_piper(with_collision=False)  # joint-limit/workspace only
    EE_MIN = (0.10, -0.35, 0.05)
    EE_MAX = (0.65, 0.35, 0.75)
    cbf = CBF.from_config(PiperWorkspaceVelocityConfig(robot, EE_MIN, EE_MAX))

    # JIT warm-up so the first real step isn't slow
    print("warming up safety_filter (JIT compile)...")
    _ = np.asarray(cbf.safety_filter(jnp.zeros(robot.num_joints),
                                     jnp.zeros(robot.num_joints)))

    # --- CAN up + env (conditional enable) ---
    ports = piper_connect.find_ports()
    piper_connect.activate(ports)
    if not piper_connect.active_ports():
        raise SystemExit("No active CAN ports. Is the Piper connected/powered?")

    env = PiperRealEnv(can_port="can0", qdot_max=args.qdot_max, dt=args.dt,
                       verbose=True)
    if not env.is_ready():
        print("\nArm not ready -> enable() will RESET (brief drop/sag). "
              "Ensure safe pose.")
    env.enable()

    # --- Target pose: start NEAR current pose for safety ---
    q0 = env.get_joint_state()
    print(f"\ncurrent q = {np.round(q0, 4)}")
    # Small, safe default target: nudge a couple joints a little.
    q_target = q0.copy()
    q_target[1] += 0.10   # shoulder
    q_target[2] -= 0.10   # elbow
    q_target = np.clip(q_target, env.q_min, env.q_max)
    print(f"target  q = {np.round(q_target, 4)}  (P-controller drives here)")

    compute_nominal = joint_space_p_controller(
        q_target, kp=args.kp, qdot_clip=args.qdot_max
    )

    # optional per-step logger
    def on_step(step, q, qdot_des, qdot_safe, solve_ms):
        pass  # run_oscbf_loop already prints every verbose_every steps

    try:
        input("\n*** OSCBF closed loop - the arm WILL move toward the target. "
              "Press Enter (Ctrl-C aborts)... ")
    except KeyboardInterrupt:
        print("\naborted; holding.")
        env.hold()
        return

    stats = run_oscbf_loop(
        env, cbf, compute_nominal,
        dt=args.dt, max_steps=args.steps,
        is_real=True, rate_limit=True,
        on_step=on_step, verbose_every=50,
    )

    q_final = env.get_joint_state()
    print(f"\nfinal q   = {np.round(q_final, 4)}")
    print(f"remaining error = {np.round(q_target - q_final, 4)}")
    print(f"loop stats: {stats}")
    print("\nArm is holding. env.power_off() ONLY if supported (it drops).")


if __name__ == "__main__":
    main()
