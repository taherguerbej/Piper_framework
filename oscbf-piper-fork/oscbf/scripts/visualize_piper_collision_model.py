"""Interactive visualization of the AgileX Piper sphere collision model.

Same control pattern as `examples/piper_self_collision_velocity.py`:
the red `point_robot` target is draggable in the PyBullet GUI, and the
arm tracks it via the velocity-OSCBF safety filter. On top of that,
this script overlays the sphere collision model (dense or reduced).

Usage:
    python -m oscbf.scripts.visualize_piper_collision_model
    python -m oscbf.scripts.visualize_piper_collision_model --self-collision
"""

import argparse

import numpy as np
import jax
import jax.numpy as jnp
from cbfpy import CBF

import oscbf.core.piper_collision_model as colmodel
from oscbf.core.manipulator import create_transform_numpy, load_piper
from oscbf.core.manipulation_env import PiperVelocityControlEnv
from oscbf.core.controllers import PoseTaskVelocityController
from oscbf.examples.piper_self_collision_velocity import (
    PiperSelfCollisionVelocityConfig,
    compute_control,
)
from oscbf.utils.visualization import visualize_3D_sphere


def _spawn_sphere(client, world_pos, radius, rgba):
    visual_id = client.createVisualShape(
        client.GEOM_SPHERE, radius=radius, rgbaColor=rgba
    )
    return client.createMultiBody(
        baseMass=0,
        basePosition=tuple(world_pos),
        baseCollisionShapeIndex=-1,
        baseVisualShapeIndex=visual_id,
    )


def visualize_collision_model(
    positions,
    radii,
    pairs=None,
    base_position=None,
    base_radius=None,
    base_sc_idxs=None,
):
    robot = load_piper()
    config = PiperSelfCollisionVelocityConfig(robot)
    cbf = CBF.from_config(config)

    env = PiperVelocityControlEnv(
        load_floor=True,
        bg_color=(1, 1, 1),
        real_time=True,
    )
    client = env.client

    client.resetDebugVisualizerCamera(
        cameraDistance=1.5,
        cameraPitch=-30.0,
        cameraYaw=45.0,
        cameraTargetPosition=(0.2, 0.0, 0.3),
    )

    kp_pos, kp_rot, kp_joint = 5.0, 2.0, 1.0
    osc_controller = PoseTaskVelocityController(
        n_joints=robot.num_joints,
        kp_task=np.concatenate([kp_pos * np.ones(3), kp_rot * np.ones(3)]),
        kp_joint=kp_joint,
        qdot_min=None,
        qdot_max=None,
    )

    @jax.jit
    def compute_control_jit(z, z_des):
        return compute_control(robot, osc_controller, cbf, z, z_des)

    # Build overlay spheres at the initial pose; we'll move them each frame.
    q0 = env.get_joint_state()[: robot.num_joints]
    joint_tfs = robot.joint_to_world_transforms(q0)

    sphere_ids = []
    sphere_link_idx = []
    sphere_local_pos = []
    for i in range(robot.num_joints):
        for j in range(len(positions[i])):
            local = np.asarray(positions[i][j])
            world = (joint_tfs[i] @ create_transform_numpy(np.eye(3), local))[:3, 3]
            sphere_ids.append(
                _spawn_sphere(client, world, radii[i][j], (1, 0, 0, 0.5))
            )
            sphere_link_idx.append(i)
            sphere_local_pos.append(local)

    # Disable collisions between overlay spheres and everything else, just in case.
    for sid in sphere_ids:
        for body in (env.robot, env.target):
            for link in range(-1, env.num_joints + 1):
                client.setCollisionFilterPair(sid, body, -1, link, 0)

    pair_line_ids = [-1] * len(pairs) if pairs is not None else []

    base_line_ids = []
    if base_position is not None:
        _spawn_sphere(client, base_position, base_radius, (1, 0.5, 0.0, 0.4))
        if base_sc_idxs is not None:
            base_line_ids = [-1] * len(base_sc_idxs)

    quat_identity = (0, 0, 0, 1)

    try:
        while True:
            joint_state = env.get_joint_state()
            ee_state_des = env.get_desired_ee_state()
            qdot_safe, _ = compute_control_jit(joint_state, ee_state_des)
            env.apply_control(qdot_safe)
            env.step()

            # Update overlay spheres.
            q = joint_state[: robot.num_joints]
            joint_tfs = robot.joint_to_world_transforms(q)
            world_positions = []
            for k, sid in enumerate(sphere_ids):
                li = sphere_link_idx[k]
                local = sphere_local_pos[k]
                world = (joint_tfs[li] @ create_transform_numpy(np.eye(3), local))[:3, 3]
                client.resetBasePositionAndOrientation(
                    sid, tuple(np.asarray(world).tolist()), quat_identity
                )
                world_positions.append(np.asarray(world))

            if pairs is not None:
                for idx, (a, b) in enumerate(pairs):
                    pair_line_ids[idx] = client.addUserDebugLine(
                        world_positions[a],
                        world_positions[b],
                        (1, 0, 0),
                        replaceItemUniqueId=pair_line_ids[idx],
                    )

            if base_position is not None and base_sc_idxs is not None:
                for idx, sc_idx in enumerate(base_sc_idxs):
                    base_line_ids[idx] = client.addUserDebugLine(
                        base_position,
                        world_positions[sc_idx],
                        (1, 0.5, 0.0),
                        replaceItemUniqueId=base_line_ids[idx],
                    )
    except KeyboardInterrupt:
        pass


def main(self_collision=False):
    if self_collision:
        base = colmodel.base_self_collision_data
        visualize_collision_model(
            colmodel.positions_list_sc,
            colmodel.radii_list_sc,
            colmodel.pairs_sc,
            base["position"],
            base["radius"],
            base["indices"],
        )
    else:
        visualize_collision_model(colmodel.positions_list, colmodel.radii_list)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--self-collision",
        action="store_true",
        help="Show the reduced self-collision layer + pairs + base sphere.",
    )
    args = parser.parse_args()
    main(self_collision=args.self_collision)
