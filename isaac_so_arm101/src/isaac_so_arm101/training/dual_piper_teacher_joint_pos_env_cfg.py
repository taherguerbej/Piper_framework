"""Joint-position wiring for the dual-Piper teacher env.

Plugs DUAL_PIPER_CFG into the scene, binds body/link names, sets left-arm
joint1 default to -1.0 rad so the camera starts facing the right arm's
workspace, and installs JointPositionActionCfg per arm (scale=0.5).
"""

from __future__ import annotations

import isaaclab_tasks.manager_based.manipulation.reach.mdp as base_mdp
from isaaclab.envs.mdp import reset_joints_by_offset
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from isaac_so_arm101.robots import DUAL_PIPER_CFG
from isaac_so_arm101.training.dual_piper_teacher_env_cfg import (
    DualPiperTeacherEnvCfg,
    ORANGE_SPHERE_VIS_CFG,
)


_LEFT_LINKS_FOR_COLLISION = ["left_link3", "left_link4", "left_link5", "left_link6"]
_RIGHT_LINKS_FOR_COLLISION = ["right_link3", "right_link4", "right_link5", "right_link6"]


@configclass
class DualPiperTeacherJointPosEnvCfg(DualPiperTeacherEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # Robot.
        robot_cfg = DUAL_PIPER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # Override left_joint1 default so the camera arm starts pointing toward
        # the right arm's workspace. Rebuild joint_pos dict to keep the rest.
        joint_pos = dict(robot_cfg.init_state.joint_pos)
        joint_pos["left_joint1"] = -1.0
        robot_cfg = robot_cfg.replace(
            init_state=robot_cfg.init_state.replace(joint_pos=joint_pos),
        )
        self.scene.robot = robot_cfg

        # Command body — right EE.
        self.commands.right_ee_pose.body_name = "right_link6"
        self.commands.right_ee_pose.goal_pose_visualizer_cfg = ORANGE_SPHERE_VIS_CFG

        # Reward body bindings.
        self.rewards.right_ee_position_tracking.params["asset_cfg"].body_names = ["right_link6"]
        self.rewards.right_ee_position_tracking_fine.params["asset_cfg"].body_names = ["right_link6"]
        self.rewards.right_ee_position_tracking_ultra.params["asset_cfg"].body_names = ["right_link6"]
        self.rewards.inter_arm_collision_penalty.params["left_asset_cfg"].body_names = _LEFT_LINKS_FOR_COLLISION
        self.rewards.inter_arm_collision_penalty.params["right_asset_cfg"].body_names = _RIGHT_LINKS_FOR_COLLISION

        # Observation body bindings for inter-arm distance.
        self.observations.policy.inter_arm_min_distance.params["left_asset_cfg"].body_names = _LEFT_LINKS_FOR_COLLISION
        self.observations.policy.inter_arm_min_distance.params["right_asset_cfg"].body_names = _RIGHT_LINKS_FOR_COLLISION

        # Actions.
        self.actions.left_arm_action = base_mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=["left_joint.*"],
            scale=0.5,
            use_default_offset=True,
        )
        self.actions.right_arm_action = base_mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=["right_joint.*"],
            scale=0.25,
            use_default_offset=True,
        )

        # Search-behavior init: sample left_joint1 uniformly in [-1.6, -0.4] rad
        # (default -1.0 ± 0.6). Forces ~1/3 of episodes to start with the target
        # outside the camera FOV cone so the teacher learns to search.
        self.events.randomize_left_joint1 = EventTerm(
            func=reset_joints_by_offset,
            mode="reset",
            params={
                "position_range": (-0.6, 0.6),
                "velocity_range": (0.0, 0.0),
                "asset_cfg": SceneEntityCfg("robot", joint_names=["left_joint1"]),
            },
        )


@configclass
class DualPiperTeacherJointPosEnvCfg_PLAY(DualPiperTeacherJointPosEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
