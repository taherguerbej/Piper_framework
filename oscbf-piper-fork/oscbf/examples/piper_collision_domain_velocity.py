"""Piper self-collision avoidance with KINEMATIC (velocity) OSCBF.

Velocity-control counterpart to self_collision.py (which uses torque control).
This is the project-correct architecture for sim-to-real on the AgileX Piper:
the hardware feedback rate is ~200 Hz which precludes dynamic OSCBF; a
velocity-level QP runs comfortably in that budget.

Barriers (all relative degree 1, expressed in h_1):
  - Self-collision sphere pairs (from piper_self_collision_data)
  - Base-collision (selected reduced spheres vs. base keep-out)
  - Joint limits (lower and upper)
  - Singularity (manipulability above tolerance)

Run:
    conda activate oscbf
    python -m oscbf.examples.piper_self_collision_velocity
"""

import numpy as np
import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
from cbfpy import CBF

from oscbf.core.manipulator import Manipulator, load_piper
from oscbf.core.manipulation_env import PiperVelocityControlEnv
from oscbf.core.oscbf_configs import OSCBFVelocityConfig
from oscbf.core.controllers import PoseTaskVelocityController


@jax.tree_util.register_static
class PiperSelfCollisionVelocityConfig(OSCBFVelocityConfig):
    """Kinematic-OSCBF config: self-collision + base + joint limits + singularity.

    State z = q (length num_joints). Control u = qdot. All barriers are
    relative degree 1 — implemented in h_1.
    """

    def __init__(self, robot: Manipulator, obstacle_positions,  obstacle_radii,):
        self.obstacle_positions = np.atleast_2d(obstacle_positions)
        self.obstacle_radii = np.atleast_1d(obstacle_radii) 
        self.q_min = robot.joint_lower_limits
        self.q_max = robot.joint_upper_limits
        #self.singularity_tol = 1e-3
        self.singularity_tol = 5e-4 #more permessive
        # rot_obj_weight=0.1 → de-prioritize EE orientation tracking in the QP
        # objective, same as the torque version. Position tracking is what
        # matters for the self-collision demo.
        super().__init__(robot, rot_obj_weight=0.1)

    def h_1(self, z, **kwargs):
        # In velocity control, state z is just q (no qdot component)
        q = z[: self.num_joints]

        # ---- Self-collision (reduced 5-sphere model) ----
        col = self.robot.link_self_collision_data(q)
        positions = col[:, :3]
        radii = col[:, 3]
        pairs = jnp.asarray(self.robot.self_collision_pairs, dtype=jnp.int32)
        pos_a = positions[pairs[:, 0]]
        pos_b = positions[pairs[:, 1]]
        rad_a = radii[pairs[:, 0]]
        rad_b = radii[pairs[:, 1]]
        h_self_collision = jnp.linalg.norm(pos_b - pos_a, axis=-1) - rad_a - rad_b

        # ---- Base self-collision (reduced spheres vs base keep-out) ----
        base_pos = jnp.asarray(self.robot.base_self_collision_position)
        base_rad = self.robot.base_self_collision_radius
        base_idxs = jnp.asarray(self.robot.base_self_collision_idxs, dtype=jnp.int32)
        base_deltas = positions[base_idxs] - base_pos
        h_base_self_collision = (
            jnp.linalg.norm(base_deltas, axis=-1)
            - radii[base_idxs]
            - base_rad
        )




        # ---- External obstacle avoidance ----

        center_deltas = (
            positions[:, None, :]
            - self.obstacle_positions[None, :, :]
        ).reshape(-1, 3)

        radii_sum = (
            radii[:, None]
            + self.obstacle_radii[None, :]
        ).reshape(-1)

        h_obstacles = (
            jnp.linalg.norm(
                center_deltas,
                axis=-1,
            )
            - radii_sum
        )
        # ---- Joint limits ----
        q_min = jnp.asarray(self.q_min)
        q_max = jnp.asarray(self.q_max)
        h_joint_limits = jnp.concatenate([q_max - q, q - q_min])


        # ---- Singularity (manipulability above tolerance) ----
        sigmas = jax.lax.linalg.svd(self.robot.ee_jacobian(q), compute_uv=False)
        h_singularity = jnp.array([jnp.prod(sigmas) - self.singularity_tol])

        return jnp.concatenate(
            [h_self_collision, h_base_self_collision, h_joint_limits, h_singularity, h_obstacles]
        )

    def alpha(self, h):
        # Single alpha (relative degree 1, no alpha_2 needed in velocity case)
        return 10.0 * h


def compute_control(
    robot: Manipulator,
    osc_controller: PoseTaskVelocityController,
    cbf: CBF,
    z: ArrayLike,
    z_ee_des: ArrayLike,
):
    """Compute safe joint velocity for the Piper.

    z is the full env state [q, qdot]; we extract q for kinematic control.
    """
    q = z[: robot.num_joints]

    # Kinematics: only need EE pose and Jacobian for velocity control —
    # no mass matrix, no Coriolis, no gravity. Much cheaper than torque.
    ee_tmat = robot.ee_transform(q)
    J = robot.ee_jacobian(q)

    # Nullspace posture goal: match q_init for smooth startup, with joint5=0.1
    # to keep clear of the wrist singularity (joint5=0 gives manipulability ~1e-6,
    # well below the singularity_tol of 1e-3).
    nullspace_posture_goal = jnp.array([0.0, 0.5, -0.5, 0.0, 0.1, 0.0])

    # Nominal joint-velocity command from the OSC velocity controller
    u_nom = osc_controller(
        q,
        pos=ee_tmat[:3, 3],
        rot=ee_tmat[:3, :3],
        des_pos=z_ee_des[:3],
        des_rot=jnp.reshape(z_ee_des[3:12], (3, 3)),
        des_vel=z_ee_des[12:15],
        des_omega=z_ee_des[15:18],
        des_q=nullspace_posture_goal,
        J=J,
    )

    # Safety filter: pass q (the velocity CBF state), not [q, qdot]
    u_safe = cbf.safety_filter(q, u_nom)
    return u_safe, u_nom


def main():
    robot = load_piper()
    obstacle_pos = np.array([
    [0.30, 0.10, 0.25],
    [0.36,-0.10, 0.22],
    [0.25, 0.00, 0.32],
])

    obstacle_rad = np.array([
        0.06,
        0.05,
        0.05,
        ]   )
    
    config = PiperSelfCollisionVelocityConfig(
    robot,
    obstacle_pos,
    obstacle_rad,
)
    cbf = CBF.from_config(config)
    env = PiperVelocityControlEnv(
    load_floor=True,
    load_table=True,
    bg_color=(1,1,1),
    real_time=True,
)
    # THEN camera
    env.client.resetDebugVisualizerCamera(
    cameraDistance=1.1,
    cameraPitch=-25,
    cameraYaw=55,
    cameraTargetPosition=(0.25,0.0,0.20),
)

    for pos, rad in zip(
        obstacle_pos,
        obstacle_rad,
    ):

        vis = env.client.createVisualShape(
            shapeType=env.client.GEOM_SPHERE,
            radius=float(rad),
            rgbaColor=[0,0,1,0.8],
        )

        col = env.client.createCollisionShape(
            shapeType=env.client.GEOM_SPHERE,
            radius=float(rad),
        )

        env.client.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=pos.tolist(),
        )   



    


    # Velocity-control gains are much smaller than torque-control gains —
    # there's no inertia to overcome, no PD on torque dynamics. Starting
    # values match the Franka velocity demo (kp_pos=5, kp_rot=2).
    kp_pos = 5.0
    kp_rot = 2.0
    kp_joint = 1.0
    osc_controller = PoseTaskVelocityController(
        n_joints=robot.num_joints,
        kp_task=np.concatenate([kp_pos * np.ones(3), kp_rot * np.ones(3)]),
        kp_joint=kp_joint,
        # Note: velocity limits will be enforced via the QP. We pass None here
        # to avoid clipping before the QP.
        qdot_min=None,
        qdot_max=None,
    )

    @jax.jit
    def compute_control_jit(z, z_des):
        return compute_control(robot, osc_controller, cbf, z, z_des)

    # Diagnostic logging (same pattern as the torque version)
    n_step = 0
    n_active = 0
    while True:
        joint_state = env.get_joint_state()
        ee_state_des = env.get_desired_ee_state()
        qdot_safe, qdot_nom = compute_control_jit(joint_state, ee_state_des)
        env.apply_control(qdot_safe)
        env.step()

        n_step += 1
        deflection = float(jnp.linalg.norm(qdot_safe - qdot_nom))
        if deflection > 1e-3:

            n_active += 1
        if n_step % 100 == 0:
            q = joint_state[: robot.num_joints]
            ee_oscbf = np.asarray(robot.ee_position(q))
            target = np.asarray(ee_state_des[:3])
            gap = float(np.linalg.norm(target - ee_oscbf))
            print(
                f"step {n_step}: CBF active {n_active}/{n_step} "
                f"({100 * n_active / n_step:.0f}%), deflection={deflection:.4f} rad/s"
            )
            print(f"  → OSCBF_EE={ee_oscbf}, target={target}, gap={gap:.3f}m")


if __name__ == "__main__":
    main()
