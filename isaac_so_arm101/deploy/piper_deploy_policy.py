"""piper_deploy_policy.py — RL lift policy on the real Piper, OSCBF-protected.

The sim-trained policy replaces the PoseTaskVelocityController as the producer
of the nominal command; everything downstream is the verified OSCBF stack:

    obs builder ──► policy.pt ──► q_des ──► velocity bridge ──► CBF QP ──► PiperRealEnv
       (50 Hz)      (frozen)              qdot_des=k·(q*−q)   safety_filter   apply_control
                                                               (100 Hz)       (integrate+clamp)

POLICY CONTRACT (must match the Isaac Lab training config EXACTLY):
    obs (25,): joint_pos_rel(8) | object_pos_in_base(3) | goal_pose_cmd(7) | last_action(7)
    act (7,):  a[0:6] arm  →  q_des = q_default + 0.5 * a[0:6]
               a[6]   gripper →  a[6] < 0 → CLOSE, else OPEN   (VERIFY: see notes)
    rate:      policy 50 Hz (sim dt 0.01 × decimation 2)

REALITY LADDER (run in this order, e-stop in hand):
    --mode dry    no enable, no commands. Prints obs/action/qdot_safe + timings.
    --mode hold   arm enabled, but commands hold current position (tests the
                  enable sequence + command path under zero intent).
    --mode live   the real thing. Starts at conservative qdot_max.

Run:
    conda activate oscbf
    python piper_deploy_policy.py --mode dry --policy /path/to/exported/policy.pt
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import jax
import jax.numpy as jnp
import torch
from cbfpy import CBF

from oscbf.core.manipulator import Manipulator, load_piper
from oscbf.core.oscbf_configs import OSCBFVelocityConfig
from piper_real_env import PiperRealEnv

# ════════════════════════════════════════════════════════════════════════════
# CONSTANTS THAT MUST MATCH TRAINING  (single source of truth: piper.py +
# piper_lift_env_cfg.py in isaac_so_arm101 — re-check after ANY retrain)
# ════════════════════════════════════════════════════════════════════════════

# Default joint pose = the elbow-up init in PIPER_CFG. action=0 ⇒ this pose.
Q_DEFAULT_ARM = np.array([0.0, 0.8, -1.2, 0.0, -0.6, 0.0])
# Finger defaults (open). Sim obs includes both finger joints.
Q_DEFAULT_FINGERS = np.array([0.05, -0.05])
Q_DEFAULT_FULL = np.concatenate([Q_DEFAULT_ARM, Q_DEFAULT_FINGERS])  # (8,)

ACTION_SCALE = 0.5          # JointPositionActionCfg(scale=0.5)
POLICY_DT = 0.02            # 50 Hz policy (sim: dt 0.01 × decimation 2)
CONTROL_DT = 0.01           # 100 Hz filter+command loop
GRIPPER_OPEN = np.array([0.05, -0.05])
GRIPPER_CLOSED = np.array([0.0, -0.001])

# Velocity bridge gain: qdot_des = K_BRIDGE * (q_des - q).
# K=5 ⇒ time constant 0.2 s toward the policy's position target. The CBF QP
# and PiperRealEnv clamps bound the result regardless.
K_BRIDGE = 5.0


# ════════════════════════════════════════════════════════════════════════════
# CBF config — your verified barrier set (self-collision + base + joint limits
# + singularity, optional external obstacle spheres), velocity formulation.
# Identical math to piper_self_collision_velocity.py / *_domain_velocity.py.
# ════════════════════════════════════════════════════════════════════════════


@jax.tree_util.register_static
class PiperDeployCBFConfig(OSCBFVelocityConfig):
    """z = q (6,), u = qdot (6,). All barriers relative degree 1 (h_1)."""

    def __init__(self, robot: Manipulator, obstacle_positions=None, obstacle_radii=None):
        if obstacle_positions is None:
            obstacle_positions = np.zeros((0, 3))
            obstacle_radii = np.zeros((0,))
        self.obstacle_positions = np.atleast_2d(obstacle_positions)
        self.obstacle_radii = np.atleast_1d(obstacle_radii)
        self.q_min = robot.joint_lower_limits
        self.q_max = robot.joint_upper_limits
        self.singularity_tol = 5e-4
        super().__init__(robot, rot_obj_weight=0.1)

    def h_1(self, z, **kwargs):
        q = z[: self.num_joints]

        # Self-collision (reduced sphere model)
        col = self.robot.link_self_collision_data(q)
        positions, radii = col[:, :3], col[:, 3]
        pairs = jnp.asarray(self.robot.self_collision_pairs, dtype=jnp.int32)
        h_self = (
            jnp.linalg.norm(positions[pairs[:, 1]] - positions[pairs[:, 0]], axis=-1)
            - radii[pairs[:, 0]] - radii[pairs[:, 1]]
        )

        # Base keep-out
        base_pos = jnp.asarray(self.robot.base_self_collision_position)
        base_rad = self.robot.base_self_collision_radius
        base_idxs = jnp.asarray(self.robot.base_self_collision_idxs, dtype=jnp.int32)
        h_base = (
            jnp.linalg.norm(positions[base_idxs] - base_pos, axis=-1)
            - radii[base_idxs] - base_rad
        )

        # Joint limits
        h_lim = jnp.concatenate(
            [jnp.asarray(self.q_max) - q, q - jnp.asarray(self.q_min)]
        )

        # Singularity (manipulability above tolerance)
        sigmas = jax.lax.linalg.svd(self.robot.ee_jacobian(q), compute_uv=False)
        h_sing = jnp.array([jnp.prod(sigmas) - self.singularity_tol])

        parts = [h_self, h_base, h_lim, h_sing]

        # Optional external obstacles (e.g. table edge, fixtures)
        if self.obstacle_positions.shape[0] > 0:
            deltas = (
                positions[:, None, :] - self.obstacle_positions[None, :, :]
            ).reshape(-1, 3)
            rsum = (radii[:, None] + self.obstacle_radii[None, :]).reshape(-1)
            parts.append(jnp.linalg.norm(deltas, axis=-1) - rsum)

        return jnp.concatenate(parts)

    def alpha(self, h):
        return 10.0 * h


# ════════════════════════════════════════════════════════════════════════════
# Policy wrapper
# ════════════════════════════════════════════════════════════════════════════


class LiftPolicy:
    """TorchScript policy with the 25-dim lift-cube observation contract."""

    def __init__(self, policy_path: str, device: str = "cpu"):
        self.device = device
        self.net = torch.jit.load(policy_path, map_location=device)
        self.net.eval()
        self.last_action = np.zeros(7, dtype=np.float32)

    def build_obs(self, q_full8, object_pos_base, goal_pos_base, goal_quat_wxyz):
        """Assemble the (25,) observation. All quantities in the ROBOT BASE frame.

        q_full8:        (8,) current arm(6)+finger(2) joint positions [rad/m]
        object_pos_base:(3,) cube position in base frame [m]
        goal_pos_base:  (3,) goal position in base frame [m]
        goal_quat_wxyz: (4,) goal orientation quaternion (w,x,y,z) — identity
                        (1,0,0,0) matches training (roll/pitch/yaw all zero).
        """
        joint_pos_rel = np.asarray(q_full8, np.float32) - Q_DEFAULT_FULL
        obs = np.concatenate([
            joint_pos_rel,                                   # (8,)
            np.asarray(object_pos_base, np.float32),         # (3,)
            np.asarray(goal_pos_base, np.float32),           # (3,)
            np.asarray(goal_quat_wxyz, np.float32),          # (4,)
            self.last_action,                                # (7,)
        ]).astype(np.float32)
        assert obs.shape == (25,), f"obs shape {obs.shape} != (25,)"
        return obs

    @torch.no_grad()
    def __call__(self, obs25):
        a = self.net(torch.from_numpy(obs25).unsqueeze(0).to(self.device))
        a = a.squeeze(0).cpu().numpy().astype(np.float32)
        self.last_action = a.copy()
        q_des_arm = Q_DEFAULT_ARM + ACTION_SCALE * a[:6]
        gripper_close = bool(a[6] < 0.0)   # VERIFY against sim (see notes)
        return q_des_arm, gripper_close, a


# ════════════════════════════════════════════════════════════════════════════
# Main loop
# ════════════════════════════════════════════════════════════════════════════


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="path to exported policy.pt")
    ap.add_argument("--mode", choices=["dry", "hold", "live"], default="dry")
    ap.add_argument("--cube", type=float, nargs=3, default=[0.30, 0.0, 0.015],
                    help="cube position in base frame [m] (v1: measured by hand)")
    ap.add_argument("--goal", type=float, nargs=3, default=[0.32, 0.0, 0.25],
                    help="goal position in base frame [m]")
    ap.add_argument("--qdot-max", type=float, default=0.3,
                    help="hardware velocity clamp [rad/s] (keep conservative)")
    ap.add_argument("--duration", type=float, default=15.0, help="run time [s]")
    args = ap.parse_args()

    goal_quat = np.array([1.0, 0.0, 0.0, 0.0])  # identity, matches training

    # ---- build the brain and the shield -------------------------------------
    policy = LiftPolicy(args.policy)
    robot = load_piper()
    cbf = CBF.from_config(PiperDeployCBFConfig(robot))

    safety_filter = jax.jit(cbf.safety_filter)

    # ---- connect to hardware (read-only at construction) --------------------
    with PiperRealEnv(qdot_max=args.qdot_max, dt=CONTROL_DT) as env:

        # JIT warmup BEFORE any motion: first call compiles (~seconds);
        # never let that stall happen mid-loop.
        q0 = env.get_joint_state()
        t0 = time.perf_counter()
        _ = np.asarray(safety_filter(jnp.asarray(q0), jnp.zeros(6)))
        print(f"[deploy] CBF JIT warmup: {time.perf_counter()-t0:.2f} s")
        for _ in range(10):  # timed warm calls
            t0 = time.perf_counter()
            _ = np.asarray(safety_filter(jnp.asarray(q0), jnp.zeros(6)))
        print(f"[deploy] warm solve: {(time.perf_counter()-t0)*1e3:.2f} ms")

        # Gripper state we COMMAND is the finger state we report in obs
        # (hardware finger feedback not used; commanded state is ground truth
        # enough for a binary gripper).
        fingers = GRIPPER_OPEN.copy()

        if args.mode in ("hold", "live"):
            input(f"[deploy] mode={args.mode}. E-stop ready? Press ENTER to enable arm...")
            env.enable()

        n_steps = int(args.duration / CONTROL_DT)
        q_des_arm = q0.copy()          # until first policy tick
        gripper_close = False
        policy_every = int(round(POLICY_DT / CONTROL_DT))   # = 2

        print(f"[deploy] starting {args.mode} loop: {n_steps} steps @ {1/CONTROL_DT:.0f} Hz")
        for i in range(n_steps):
            t_loop = time.perf_counter()
            q = env.get_joint_state()

            # ---- policy tick @ 50 Hz ----------------------------------------
            if i % policy_every == 0:
                q_full8 = np.concatenate([q, fingers])
                obs = policy.build_obs(q_full8, args.cube, args.goal, goal_quat)
                q_des_arm, gripper_close, raw_a = policy(obs)

            # ---- velocity bridge + CBF @ 100 Hz ------------------------------
            qdot_des = K_BRIDGE * (q_des_arm - q)
            qdot_safe = np.asarray(
                safety_filter(jnp.asarray(q), jnp.asarray(qdot_des))
            )

            # ---- act ----------------------------------------------------------
            if args.mode == "live":
                env.apply_control(qdot_safe)
                new_fingers = GRIPPER_CLOSED if gripper_close else GRIPPER_OPEN
                if not np.array_equal(new_fingers, fingers):
                    # command_gripper via the wrapper; transition-only to keep
                    # CAN traffic down. Hardware takes TOTAL opening in meters
                    # (0..0.07); the wrapper maps the binary state for us.
                    env.set_gripper(open_=not gripper_close)
                fingers = new_fingers
            elif args.mode == "hold":
                env.apply_control(np.zeros(6))   # exercise command path, no motion

            # ---- telemetry ------------------------------------------------------
            if i % 50 == 0:
                defl = float(np.linalg.norm(qdot_safe - qdot_des))
                print(
                    f"[{i*CONTROL_DT:6.2f}s] |qdot_des|={np.linalg.norm(qdot_des):.3f} "
                    f"|qdot_safe|={np.linalg.norm(qdot_safe):.3f} "
                    f"deflection={defl:.3f} grip={'CLOSE' if gripper_close else 'open'} "
                    f"loop={(time.perf_counter()-t_loop)*1e3:.1f}ms"
                )

            # rate keeping
            sleep = CONTROL_DT - (time.perf_counter() - t_loop)
            if sleep > 0:
                time.sleep(sleep)
            elif i % 100 == 0 and sleep < -0.002:
                print(f"[deploy] WARNING: loop overran by {-sleep*1e3:.1f} ms")

        print("[deploy] done. Context manager will leave the arm safe.")


if __name__ == "__main__":
    main()
