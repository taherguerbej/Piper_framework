"""DualPiperFullConfig: per-arm single-arm stack + inter-arm mutual collision.

12-DOF state z = [q_left, q_right]. Control u = [qdot_left, qdot_right].

Per arm (computed for BOTH left and right):
  * joint limits
  * table plane            (dense 12-sphere model, world z)
  * self-collision pairs   (reduced 5-sphere model, arm-local)
  * base keep-out          (reduced spheres vs that arm's base, arm-local)

Shared:
  * inter-arm collision    (every left sphere vs every right sphere, world frame)
    - follows oscbf/examples/genesis/piper_dual_arm.py exactly:
      pL = colL + bL, pR = colR + bR, h = |pL-pR| - (rL+rR) - margin

NO EE workspace box (dropped for the dual scenario).

Frames:
  - joint limits / self-collision / base : arm-local (offset-independent)
  - table                                : world z; offsets are y-only (z=0),
                                           so local z == world z, no shift
  - inter-arm                            : world frame, base offsets applied

Identity objective (P = I), alpha = gain * h. Matches both source scripts.
"""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp

from cbfpy import CBFConfig

N_DOF = 6
OFFSET_LEFT  = (0.0, -0.15, 0.0)
OFFSET_RIGHT = (0.0, +0.15, 0.0)
INTER_ARM_SAFETY_MARGIN = 0.03 # 3 cm margin between arms


@jax.tree_util.register_static
class DualPiperFullConfig(CBFConfig):
    def __init__(self, left_robot, right_robot,
                 base_offset_left=OFFSET_LEFT, base_offset_right=OFFSET_RIGHT,
                 table_z=0.0, table_margin=0.05,
                 inter_arm_margin=INTER_ARM_SAFETY_MARGIN,
                 alpha_gain=15.0, qdot_max=0.3, objective="identity",
                 joint_limit_factor=1.0,
                 joint_limits_left=None, joint_limits_right=None,
                 arm_weights=(1.0, 1.0), relax_cbf=True, solver_tol=1e-3):
        weights = np.asarray(arm_weights, dtype=float)
        if weights.shape != (2,) or not np.all(np.isfinite(weights)) or np.any(weights <= 0):
            raise ValueError("arm_weights must contain two finite positive values")
        self.arm_weights = tuple(float(w) for w in weights)
        self._weights = tuple(np.repeat(weights, N_DOF))
        self.left = left_robot
        self.right = right_robot
        # (B5) Optional per-arm (lower, upper) limit overrides, as numpy pairs.
        # None = use the URDF limits. These are applied BEFORE joint_limit_factor
        # shrinks the envelope, so a physical clamp and the training-soft-limit
        # factor compose rather than fight.
        self._lim_left = joint_limits_left
        self._lim_right = joint_limits_right
        self.bL = np.asarray(base_offset_left, dtype=np.float64)
        self.bR = np.asarray(base_offset_right, dtype=np.float64)
        self.table_z = float(table_z) + float(table_margin)
        self.inter_margin = float(inter_arm_margin)
        self.alpha_gain = float(alpha_gain)
        self.objective = objective
        # Shrink the joint-limit barrier to this fraction of each joint's
        # range (about the midpoint). 1.0 = hard URDF limits (legacy).
        # 0.9 mirrors Isaac Lab training's soft_joint_pos_limit_factor=0.9:
        # policies trained there never saw the outer 10% of the range, and on
        # real hardware letting them lean on the hard stop grinds the motor
        # (right j6 driver fault, first live run 2026-07-16).
        self.joint_limit_factor = float(joint_limit_factor)

        u_max = np.concatenate([np.asarray(left_robot.joint_max_velocities),
                                np.asarray(right_robot.joint_max_velocities)])
        super().__init__(n=2 * N_DOF, m=2 * N_DOF, u_min=-u_max, u_max=+u_max,
                         relax_cbf=relax_cbf, solver_tol=solver_tol)
        # Certify exactly what we execute (override URDF firmware max)
        self.u_min = -qdot_max * np.ones(2 * N_DOF)
        self.u_max =  qdot_max * np.ones(2 * N_DOF)

    def f(self, z, *a, **k):
        return jnp.zeros(self.n)

    def g(self, z, *a, **k):
        return jnp.eye(self.n)

    # Weighted nominal tracking. Defaults reproduce the legacy identity objective.
    def P(self, z, u_des, *a, **k):
        return jnp.diag(jnp.asarray(self._weights))

    def q(self, z, u_des, *a, **k):
        return -jnp.asarray(self._weights) * jnp.asarray(u_des)

    # ---- per-arm single-arm barrier stack ----
    def _single_arm_h(self, q, robot, limits=None):
        # joint limits, optionally shrunk about the range midpoint
        if limits is None:
            lo = jnp.asarray(robot.joint_lower_limits)
            hi = jnp.asarray(robot.joint_upper_limits)
        else:
            lo = jnp.asarray(limits[0])
            hi = jnp.asarray(limits[1])
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo) * self.joint_limit_factor
        h_joint = jnp.concatenate([
            (mid + half) - q,
            q - (mid - half),
        ])
        # table: dense spheres, every sphere bottom above table_z
        # (offsets are y-only so world z == local z here)
        dense = robot.link_collision_data(q)            # (K, 4)
        h_table = dense[:, 2] - dense[:, 3] - self.table_z
        # self-collision: reduced spheres, pair distances (arm-local)
        sc = robot.link_self_collision_data(q)          # (M, 4)
        sc_pos = sc[:, :3]; sc_rad = sc[:, 3]
        pairs = jnp.asarray(robot.self_collision_pairs, dtype=jnp.int32)
        h_self = (jnp.linalg.norm(sc_pos[pairs[:, 1]] - sc_pos[pairs[:, 0]], axis=-1)
                  - sc_rad[pairs[:, 0]] - sc_rad[pairs[:, 1]])
        # base keep-out: reduced spheres vs that arm's base (arm-local)
        base_pos = jnp.asarray(robot.base_self_collision_position)
        base_rad = robot.base_self_collision_radius
        base_idxs = jnp.asarray(robot.base_self_collision_idxs, dtype=jnp.int32)
        h_base = (jnp.linalg.norm(sc_pos[base_idxs] - base_pos, axis=-1)
                  - sc_rad[base_idxs] - base_rad)
        return jnp.concatenate([h_joint, h_table, h_self, h_base])

    def h_1(self, z, **kwargs):
        qL, qR = z[:N_DOF], z[N_DOF:]

        # per-arm stacks
        hL = self._single_arm_h(qL, self.left, self._lim_left)
        hR = self._single_arm_h(qR, self.right, self._lim_right)

        # inter-arm: every left sphere vs every right sphere (world frame)
        colL = self.left.link_collision_data(qL)        # (K, 4)
        colR = self.right.link_collision_data(qR)
        pL = colL[:, :3] + jnp.asarray(self.bL)
        pR = colR[:, :3] + jnp.asarray(self.bR)
        rL = colL[:, 3]; rR = colR[:, 3]
        d = jnp.linalg.norm(pL[:, None, :] - pR[None, :, :], axis=-1)
        h_inter = (d - (rL[:, None] + rR[None, :]) - self.inter_margin).reshape(-1)

        return jnp.concatenate([hL, hR, h_inter])

    def alpha(self, h):
        return self.alpha_gain * h
