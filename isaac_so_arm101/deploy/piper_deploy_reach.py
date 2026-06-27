"""piper_deploy_reach.py — REACH policy through the OSCBF stack (Layers 6+7).

Reach-task variant of the deploy node. Differences from the lift version:
  * obs (29,): joint_pos_rel(8) | joint_vel_rel(8) | pose_command(7) | last_action(6)
  * act  (6,): arm only, no gripper
  * pose_command quaternion comes from the TRAINED pitch value — read it from
    logs/rsl_rl/piper_reach/<RUN>/params/env.yaml and pass --goal-pitch.
    (unfixed cfg: 90.0 [rad!]; fixed cfg: 1.5708; identity: 0.0)
  * joint_vel comes from the backend. PyBullet provides it directly. NOTE:
    because of joint_vel in the obs, THIS policy is sim-only — the real
    Piper's velocity readout is unreliable. Hardware reach = retrain without
    joint_vel first.

dtype: everything is cast to float32 at the torch↔jax boundary (JAX default).

Run (Layer 6+7, zero hardware):
    conda activate oscbf
    python piper_deploy_reach.py \
        --policy /mnt/data/isaac_so_arm101/logs/rsl_rl/piper_reach/<RUN>/exported/policy.pt \
        --goal-pos 0.35 0.12 0.30 --goal-pitch <value from env.yaml>
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
print("JAX x64 enabled")
import jax.numpy as jnp
import torch
from cbfpy import CBF

from oscbf.core.manipulator import Manipulator, load_piper
from oscbf.core.manipulation_env import PiperVelocityControlEnv
from oscbf.core.oscbf_configs import OSCBFVelocityConfig

# ════════════════════════════════════════════════════════════════════════════
# CONTRACT (cross-check against golden_pairs_reach.npz metadata!)
# ════════════════════════════════════════════════════════════════════════════

Q_DEFAULT_ARM = np.array([0.0, 0.8, -1.2, 0.0, -0.6, 0.0], dtype=np.float32)
Q_DEFAULT_FINGERS = np.array([0.05, -0.05], dtype=np.float32)
Q_DEFAULT_FULL = np.concatenate([Q_DEFAULT_ARM, Q_DEFAULT_FINGERS])  # (8,)

ACTION_SCALE = 0.5
POLICY_DT = 0.02       # 50 Hz policy
CONTROL_DT = 0.01      # 100 Hz filter loop
K_BRIDGE = 5.0

OBS_DIM = 29
ACT_DIM = 6


# ════════════════════════════════════════════════════════════════════════════
# CBF config — verified barrier set, velocity formulation (z=[q], u=qdot)
# ════════════════════════════════════════════════════════════════════════════


@jax.tree_util.register_static
class PiperDeployCBFConfig(OSCBFVelocityConfig):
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

        col = self.robot.link_self_collision_data(q)
        positions, radii = col[:, :3], col[:, 3]
        pairs = jnp.asarray(self.robot.self_collision_pairs, dtype=jnp.int32)
        h_self = (
            jnp.linalg.norm(positions[pairs[:, 1]] - positions[pairs[:, 0]], axis=-1)
            - radii[pairs[:, 0]] - radii[pairs[:, 1]]
        )

        base_pos = jnp.asarray(self.robot.base_self_collision_position)
        base_rad = self.robot.base_self_collision_radius
        base_idxs = jnp.asarray(self.robot.base_self_collision_idxs, dtype=jnp.int32)
        h_base = (
            jnp.linalg.norm(positions[base_idxs] - base_pos, axis=-1)
            - radii[base_idxs] - base_rad
        )

        h_lim = jnp.concatenate(
            [jnp.asarray(self.q_max) - q, q - jnp.asarray(self.q_min)]
        )

        sigmas = jax.lax.linalg.svd(self.robot.ee_jacobian(q), compute_uv=False)
        h_sing = jnp.array([jnp.prod(sigmas) - self.singularity_tol])

        parts = [h_self, h_base, h_lim, h_sing]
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
# Reach policy wrapper (29 obs → 6 act)
# ════════════════════════════════════════════════════════════════════════════


class ReachPolicy:
    def __init__(self, policy_path: str):
        self.net = torch.jit.load(policy_path, map_location="cpu")
        self.net.eval()
        self.last_action = np.zeros(ACT_DIM, dtype=np.float32)

    def build_obs(self, q_full8, qdot_full8, goal_pos, goal_quat_wxyz):
        obs = np.concatenate([
            np.asarray(q_full8, np.float32) - Q_DEFAULT_FULL,    # joint_pos_rel (8)
            np.asarray(qdot_full8, np.float32),                  # joint_vel_rel (8)  (default vel = 0)
            np.asarray(goal_pos, np.float32),                    # command pos   (3)
            np.asarray(goal_quat_wxyz, np.float32),              # command quat  (4)
            self.last_action,                                    # last action   (6)
        ]).astype(np.float32)
        assert obs.shape == (OBS_DIM,), f"obs shape {obs.shape} != ({OBS_DIM},)"
        return obs

    @torch.no_grad()
    def __call__(self, obs):
        a = self.net(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy().astype(np.float32)
        self.last_action = a.copy()
        q_des_arm = Q_DEFAULT_ARM + ACTION_SCALE * a  # (6,)
        return q_des_arm, a


# ════════════════════════════════════════════════════════════════════════════
# Main: Layer 6 (filter smoke) + Layer 7 (closed loop in PyBullet)
# ════════════════════════════════════════════════════════════════════════════


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--goal-pos", type=float, nargs=3, default=[0.35, 0.12, 0.30],
                    help="goal EE position [m] — keep INSIDE the trained band "
                         "(check pos_x/pos_y/pos_z ranges in the run's env.yaml)")
    ap.add_argument("--goal-pitch", type=float, required=True,
                    help="pitch [RADIANS] exactly as in the run's env.yaml "
                         "(unfixed cfg: 90.0, fixed: 1.5708, identity: 0.0)")
    ap.add_argument("--duration", type=float, default=12.0)
    ap.add_argument("--obstacle", action="store_true",
                    help="add one obstacle sphere between start and goal "
                         "(the thesis demo in miniature)")
    args = ap.parse_args()

    p = float(args.goal_pitch)
    goal_quat = np.array([np.cos(p / 2), 0.0, np.sin(p / 2), 0.0], dtype=np.float32)
    goal_pos = np.asarray(args.goal_pos, np.float32)
    print(f"[reach] goal pos = {goal_pos}, pitch = {p} rad → quat(wxyz) = {np.round(goal_quat,4)}")

    policy = ReachPolicy(args.policy)
    robot = load_piper()

    obstacle_pos = obstacle_rad = None
    if args.obstacle:
        obstacle_pos = np.array([[0.28, 0.06, 0.28]])
        obstacle_rad = np.array([0.05])
    cbf = CBF.from_config(PiperDeployCBFConfig(robot, obstacle_pos, obstacle_rad))
    safety_filter = jax.jit(cbf.safety_filter)

    env = PiperVelocityControlEnv(load_floor=True, bg_color=(1, 1, 1), real_time=False)
    gvis = env.client.createVisualShape(
        shapeType=env.client.GEOM_SPHERE, radius=0.02, rgbaColor=[0.1, 0.8, 0.1, 0.7]
    )
    env.client.createMultiBody(baseMass=0, baseVisualShapeIndex=gvis,
                               basePosition=goal_pos.tolist())
    if args.obstacle:
        ovis = env.client.createVisualShape(
            shapeType=env.client.GEOM_SPHERE, radius=float(obstacle_rad[0]),
            rgbaColor=[0.2, 0.2, 0.9, 0.8],
        )
        env.client.createMultiBody(baseMass=0, baseVisualShapeIndex=ovis,
                                   basePosition=obstacle_pos[0].tolist())

    # ---- Layer 6: filter smoke test (float32 everywhere at the boundary) ----
    state = np.asarray(env.get_joint_state(), np.float64)
    q0 = state[:6]

    out = np.asarray(
        safety_filter(
            jnp.asarray(q0, dtype=jnp.float64),
            jnp.zeros(6, dtype=jnp.float64)
        )
    )
    print(f"[L6] JIT warmup {time.perf_counter()-t0:.2f}s, qdot_safe(0) = {np.round(out,4)}")
    t0 = time.perf_counter()
    for _ in range(20):
        out = np.asarray(safety_filter(jnp.asarray(q0, jnp.float32),
                                       jnp.zeros(6, jnp.float32)))
    print(f"[L6] warm solve: {(time.perf_counter()-t0)/20*1e3:.2f} ms  ✅ OSCBF operational")

    # ---- Layer 7: closed loop -------------------------------------------------
    n_steps = int(args.duration / CONTROL_DT)
    policy_every = int(round(POLICY_DT / CONTROL_DT))
    q_des_arm = q0[:6].copy()

    print(f"[L7] closed loop: {n_steps} steps")
    for i in range(n_steps):
        state = np.asarray(env.get_joint_state(), np.float32)
        q, qdot = state[:6], state[6:12]

        if i % policy_every == 0:
            # OSCBF model has a fixed gripper: synthesize the finger entries
            # at their training defaults (open, zero velocity).
            q_full8 = np.concatenate([q, Q_DEFAULT_FINGERS])
            qdot_full8 = np.concatenate([qdot, np.zeros(2, np.float32)])
            obs = policy.build_obs(q_full8, qdot_full8, goal_pos, goal_quat)
            q_des_arm, _raw = policy(obs)

        qdot_des = (K_BRIDGE * (q_des_arm - q)).astype(np.float32)
        qdot_safe = np.asarray(
            safety_filter(jnp.asarray(q, jnp.float32), jnp.asarray(qdot_des, jnp.float32))
        )

        env.apply_control(qdot_safe)
        env.step()

        if i % 100 == 0:
            ee = np.asarray(robot.ee_position(jnp.asarray(q, jnp.float32)))
            gap = float(np.linalg.norm(goal_pos - ee))
            defl = float(np.linalg.norm(qdot_safe - qdot_des))
            print(f"[{i*CONTROL_DT:6.2f}s] EE={np.round(ee,3)} gap={gap:.3f}m "
                  f"|qdot_des|={np.linalg.norm(qdot_des):.2f} defl={defl:.3f}")

    ee = np.asarray(robot.ee_position(jnp.asarray(q, jnp.float32)))
    gap = float(np.linalg.norm(goal_pos - ee))
    print(f"\n[L7] FINAL: EE={np.round(ee,3)}, gap to goal = {gap*100:.1f} cm "
          f"({'PASS ✅' if gap < 0.05 else 'inspect — expected <5 cm'})")


if __name__ == "__main__":
    main()
