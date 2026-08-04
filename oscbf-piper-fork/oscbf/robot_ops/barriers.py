"""SIM-ONLY module (pure math): JAX CBF configs built from config.BarrierSet.

Ported in behavior from run_filtered_smooth.py / run_filtered_random_self_ext_col_v3.py:
the full barrier family (joint limits + EE box + table via dense collision
spheres + reduced self-collision pairs + base keep-out) and the relaxed
homing family (joint limits + table only). Nothing here touches hardware.
"""

from __future__ import annotations

import numpy as np
import jax
import jax.numpy as jnp
from cbfpy import CBF

from oscbf.core.oscbf_configs import OSCBFVelocityConfig
from oscbf.robot_ops.config import BarrierSet


@jax.tree_util.register_static
class FullBarrierVelocityConfig(OSCBFVelocityConfig):
    """Velocity OSCBF: joint limits + EE box + table(dense) + self-coll + base."""

    def __init__(self, robot, barriers: BarrierSet, qdot_max: float):
        self.q_min = np.asarray(robot.joint_lower_limits)
        self.q_max = np.asarray(robot.joint_upper_limits)
        self.ee_min = np.asarray(barriers.ee_min) + barriers.margin
        self.ee_max = np.asarray(barriers.ee_max) - barriers.margin
        self.table_z = float(barriers.table_z) + float(barriers.table_margin)
        self.alpha_gain = float(barriers.alpha_gain)
        # Parent has its OWN `objective` parameter; pass through, don't clobber.
        super().__init__(robot, objective=barriers.objective)
        # QP control bounds = the same clamp the env enforces, so the filter
        # certifies exactly what gets executed (handoff section 3).
        self.u_min = -qdot_max * np.ones(self.num_joints)
        self.u_max = qdot_max * np.ones(self.num_joints)

    def h_1(self, z, **kwargs):
        q = z[: self.num_joints]
        ee = self.robot.ee_position(q)
        dense = self.robot.link_collision_data(q)
        h_table = dense[:, 2] - dense[:, 3] - self.table_z
        sc = self.robot.link_self_collision_data(q)
        sc_pos = sc[:, :3]
        sc_rad = sc[:, 3]
        pairs = jnp.asarray(self.robot.self_collision_pairs, dtype=jnp.int32)
        h_self = (
            jnp.linalg.norm(sc_pos[pairs[:, 1]] - sc_pos[pairs[:, 0]], axis=-1)
            - sc_rad[pairs[:, 0]]
            - sc_rad[pairs[:, 1]]
        )
        base_pos = jnp.asarray(self.robot.base_self_collision_position)
        base_rad = self.robot.base_self_collision_radius
        base_idxs = jnp.asarray(self.robot.base_self_collision_idxs, dtype=jnp.int32)
        h_base = (
            jnp.linalg.norm(sc_pos[base_idxs] - base_pos, axis=-1)
            - sc_rad[base_idxs]
            - base_rad
        )
        h_joint = jnp.concatenate(
            [jnp.asarray(self.q_max) - q, q - jnp.asarray(self.q_min)]
        )
        h_box = jnp.concatenate(
            [jnp.asarray(self.ee_max) - ee, ee - jnp.asarray(self.ee_min)]
        )
        return jnp.concatenate([h_joint, h_box, h_table, h_self, h_base])

    def alpha(self, h):
        return self.alpha_gain * h


@jax.tree_util.register_static
class HomingVelocityConfig(OSCBFVelocityConfig):
    """RELAXED filter for HOMING ONLY: joint limits + table.

    The full filter's reduced-model self-collision and base barriers are
    conservative and can mark a physically-safe pose as a small (~cm)
    violation, which blocks homing (handoff H6). The main loop always uses
    the FULL filter; only homing (and the parking move in `off`) is relaxed.

    objective="identity" (2026-07-21 fix): the base class defaults to
    "task" (EE-Cartesian-space tracking via the Jacobian/mass matrix), which
    silently spreads a single-joint go_home request across every joint even
    when every barrier margin is comfortably satisfied - confirmed via a
    constraint-by-constraint check (all 29 h's strongly positive, none
    binding) that reproduced the long-known "may stall short on j4 or j6"
    symptom for a plain single-joint move. go_home's P-controller already
    computes its target in JOINT space, so the filter's objective must track
    joint-space error, not task-space error.
    """

    def __init__(self, robot, qdot_max: float, table_z: float = 0.0,
                 table_margin: float = 0.05):
        self.q_min = np.asarray(robot.joint_lower_limits)
        self.q_max = np.asarray(robot.joint_upper_limits)
        self.table_z = float(table_z) + float(table_margin)
        super().__init__(robot, objective="identity")
        self.u_min = -qdot_max * np.ones(self.num_joints)
        self.u_max = qdot_max * np.ones(self.num_joints)

    def h_1(self, z, **kwargs):
        q = z[: self.num_joints]
        dense = self.robot.link_collision_data(q)
        h_table = dense[:, 2] - dense[:, 3] - self.table_z
        h_joint = jnp.concatenate(
            [jnp.asarray(self.q_max) - q, q - jnp.asarray(self.q_min)]
        )
        return jnp.concatenate([h_joint, h_table])

    def alpha(self, h):
        return 10.0 * h


def build_full_cbf(robot, barriers: BarrierSet, qdot_max: float,
                   warmup_q=None) -> CBF:
    """Build + JIT-warm the full-barrier safety filter."""
    cbf = CBF.from_config(FullBarrierVelocityConfig(robot, barriers, qdot_max))
    if warmup_q is not None:
        _ = np.asarray(cbf.safety_filter(jnp.asarray(warmup_q), jnp.zeros(6)))
    return cbf


def build_homing_cbf(robot, qdot_max: float, warmup_q=None) -> CBF:
    """Build + JIT-warm the relaxed (limits + table) homing filter."""
    cbf = CBF.from_config(HomingVelocityConfig(robot, qdot_max))
    if warmup_q is not None:
        _ = np.asarray(cbf.safety_filter(jnp.asarray(warmup_q), jnp.zeros(6)))
    return cbf
