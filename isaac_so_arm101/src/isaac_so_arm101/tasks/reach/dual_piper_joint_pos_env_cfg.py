"""Dual-Piper visual reach — joint-position-action wiring layer.

Mirrors the dual_nero_joint_pos_env_cfg.py pattern: takes the base env
config, plugs in DUAL_PIPER_CFG, binds the body names that the rewards /
commands need, and switches actions to JointPositionActionCfg.

The ZED camera also gets bound here because its prim path is robot-specific.
"""

import isaaclab.sim as sim_utils
import isaaclab_tasks.manager_based.manipulation.reach.mdp as mdp
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass

from isaac_so_arm101.robots import DUAL_PIPER_CFG  # noqa: F401
from isaac_so_arm101.tasks.reach.dual_piper_visual_reach_env_cfg import (
    DualPiperVisualReachEnvCfg,
    ORANGE_SPHERE_VIS_CFG,
)


# Link sets used for inter-arm collision distance check. The first 4 links of
# each arm cover the bulk volume; sampling all of them keeps the per-step cost
# bounded (cdist is 4×4 per env).
_LEFT_LINKS_FOR_COLLISION = ["left_link3", "left_link4", "left_link5", "left_link6"]
_RIGHT_LINKS_FOR_COLLISION = ["right_link3", "right_link4", "right_link5", "right_link6"]


@configclass
class DualPiperVisualReachJointPosEnvCfg(DualPiperVisualReachEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # Robot.
        self.scene.robot = DUAL_PIPER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        # ZED camera on the LEFT arm's link6 — same offset / intrinsics as the
        # single-arm piper_visual_reach_env_cfg.
        self.scene.zed_cam = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/left_link6/zed_cam",
            update_period=0.0,
            height=60,
            width=96,
            data_types=["rgb", "distance_to_camera"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=7.34,
                horizontal_aperture=20.955,
                clipping_range=(0.05, 5.0),
            ),
            offset=CameraCfg.OffsetCfg(
                pos=(-0.08374, 0.00111, 0.035),
                rot=(0.92388, 0.0, 0.0, -0.38268),
                convention="ros",
            ),
        )

        # Reward body bindings.
        self.rewards.right_ee_position_tracking.params["asset_cfg"].body_names = ["right_link6"]
        self.rewards.right_ee_position_tracking_fine.params["asset_cfg"].body_names = ["right_link6"]
        self.rewards.inter_arm_collision.params["left_asset_cfg"].body_names = _LEFT_LINKS_FOR_COLLISION
        self.rewards.inter_arm_collision.params["right_asset_cfg"].body_names = _RIGHT_LINKS_FOR_COLLISION

        # Command body — right_link6 (the right arm's EE).
        self.commands.right_ee_pose.body_name = "right_link6"
        self.commands.right_ee_pose.goal_pose_visualizer_cfg = ORANGE_SPHERE_VIS_CFG

        # Joint-position actions, one per arm.
        self.actions.left_arm_action = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=["left_joint.*"],
            scale=0.5,
            use_default_offset=True,
        )
        self.actions.right_arm_action = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=["right_joint.*"],
            scale=0.5,
            use_default_offset=True,
        )


@configclass
class DualPiperVisualReachJointPosEnvCfg_PLAY(DualPiperVisualReachJointPosEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
