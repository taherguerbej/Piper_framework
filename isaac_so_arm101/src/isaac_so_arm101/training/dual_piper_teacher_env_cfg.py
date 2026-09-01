"""Dual-Piper reach-on-estimated-target env (v3).

State-based MLP training: no camera rendering, no images. v3 change: the
policy no longer observes the TRUE target position — it observes a simulated
perception estimate (per-episode bias + per-step noise + 1-step delay +
FOV-conditional dropout) plus a staleness scalar. Rewards remain privileged
(true target). The policy simultaneously learns

  a) camera-arm pointing (left arm keeps the target in the FOV cone — now
     doubly important since losing it freezes the estimate), and
  b) task-arm reaching  (right arm reaches the estimated target).

Observation group: 51D flat (36 proprio/action + 3 estimated target +
3 est-EE-to-target + 1 staleness + 1 inter-arm distance + 7 camera pose).
Actions: 12D joint-position, 6 per arm, scale 0.5 left / 0.25 right.
Collision avoidance: same distance-based soft penalty as the visual variant.
"""

from __future__ import annotations

import math
from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ActionTermCfg as ActionTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import isaac_so_arm101.tasks.reach.mdp as reach_mdp
import isaac_so_arm101.training.mdp as teacher_mdp


##
# Marker.
##

ORANGE_SPHERE_VIS_CFG = VisualizationMarkersCfg(
    prim_path="/Visuals/Command/right_goal_pose",
    markers={
        "sphere": sim_utils.SphereCfg(
            radius=0.03,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.5, 0.0)),
        ),
    },
)


##
# Fixed offset from left_link6 to the ZED left-optical frame.
# Same values used by the visual env's CameraCfg.OffsetCfg — treated here as an
# analytic frame transform since the teacher does not spawn a camera prim.
##

ZED_OPTICAL_OFFSET_POS = (-0.08374, 0.00111, 0.035)
ZED_OPTICAL_OFFSET_QUAT = (0.92388, 0.0, 0.0, -0.38268)  # wxyz


##
# Scene — NO CameraCfg.
##


@configclass
class DualPiperTeacherSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )
    robot: ArticulationCfg = MISSING  # bound by joint-pos child
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0),
    )


##
# Commands — target for right arm; range chosen to sit inside the left camera's
# nominal FOV from its default pose (left_joint1 = -1.0 rad turns the camera
# toward the right arm's workspace).
##


@configclass
class CommandsCfg:
    right_ee_pose = reach_mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name=MISSING,
        resampling_time_range=(4.0, 4.0),
        debug_vis=True,
        ranges=reach_mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(0.25, 0.40),
            pos_y=(-0.30, -0.05),
            pos_z=(0.25, 0.45),
            roll=(-math.pi / 6, math.pi / 6),
            pitch=(3 * math.pi / 2, 3 * math.pi / 2),
            yaw=(8 * math.pi / 9, 10 * math.pi / 9),
        ),
    )


##
# Actions.
##


@configclass
class ActionsCfg:
    left_arm_action: ActionTerm = MISSING
    right_arm_action: ActionTerm = MISSING


##
# Observations — single "policy" group, 51D flat.
##


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        # Left arm proprioception.
        left_joint_pos_rel = ObsTerm(
            func=reach_mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["left_joint.*"])},
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        left_joint_vel_rel = ObsTerm(
            func=reach_mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["left_joint.*"])},
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        left_last_action = ObsTerm(
            func=reach_mdp.last_action, params={"action_name": "left_arm_action"}
        )
        # Right arm proprioception.
        right_joint_pos_rel = ObsTerm(
            func=reach_mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["right_joint.*"])},
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        right_joint_vel_rel = ObsTerm(
            func=reach_mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["right_joint.*"])},
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        right_last_action = ObsTerm(
            func=reach_mdp.last_action, params={"action_name": "right_arm_action"}
        )
        # Simulated perception estimate (v3) — the true target is NOT observed.
        # NOTE: estimated_target_position must come before its dependents
        # (estimated_ee_to_target, estimate_staleness read its delayed output).
        estimated_target_position = ObsTerm(
            func=teacher_mdp.estimated_target_position,
            params={
                "command_name": "right_ee_pose",
                "body_name": "left_link6",
                "offset_pos": ZED_OPTICAL_OFFSET_POS,
                "offset_quat": ZED_OPTICAL_OFFSET_QUAT,
                "half_fov_deg": teacher_mdp.POINTING_CONE_HALF_FOV_DEG,  # 55.0, unchanged; renamed 2026-09-01 so the camera field could move alone
                "noise_std": 0.01,
                "bias_mag": 0.01,
                "ee_body_name": "right_link6",
            },
        )
        est_ee_to_target = ObsTerm(
            func=teacher_mdp.estimated_ee_to_target,
            params={"ee_body_name": "right_link6"},
        )
        estimate_staleness = ObsTerm(func=teacher_mdp.estimate_staleness)
        inter_arm_min_distance = ObsTerm(
            func=teacher_mdp.inter_arm_min_distance,
            params={
                "left_asset_cfg": SceneEntityCfg("robot", body_names=MISSING),
                "right_asset_cfg": SceneEntityCfg("robot", body_names=MISSING),
            },
        )
        left_camera_frame_pose = ObsTerm(
            func=teacher_mdp.left_camera_frame_pose,
            params={
                "body_name": "left_link6",
                "offset_pos": ZED_OPTICAL_OFFSET_POS,
                "offset_quat": ZED_OPTICAL_OFFSET_QUAT,
            },
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


##
# Events.
##


@configclass
class EventCfg:
    reset_robot_joints = EventTerm(
        func=reach_mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (0.5, 1.5), "velocity_range": (0.0, 0.0)},
    )


##
# Rewards.
##


@configclass
class RewardsCfg:
    right_ee_position_tracking = RewTerm(
        func=reach_mdp.position_command_error_tanh,
        weight=2.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=MISSING),
            "std": 0.3,
            "command_name": "right_ee_pose",
        },
    )
    right_ee_position_tracking_fine = RewTerm(
        func=reach_mdp.position_command_error_tanh,
        weight=3.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=MISSING),
            "std": 0.1,
            "command_name": "right_ee_pose",
        },
    )
    right_ee_position_tracking_ultra = RewTerm(
        func=reach_mdp.position_command_error_tanh,
        weight=4.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=MISSING),
            "std": 0.02,
            "command_name": "right_ee_pose",
        },
    )
    left_camera_pointing = RewTerm(
        func=teacher_mdp.left_camera_pointing_cone,
        weight=0.15,
        params={
            "body_name": "left_link6",
            "offset_pos": ZED_OPTICAL_OFFSET_POS,
            "offset_quat": ZED_OPTICAL_OFFSET_QUAT,
            "command_name": "right_ee_pose",
            "half_fov_deg": teacher_mdp.POINTING_CONE_HALF_FOV_DEG,  # 55.0, unchanged; renamed 2026-09-01 so the camera field could move alone
        },
    )
    inter_arm_collision_penalty = RewTerm(
        func=reach_mdp.inter_arm_collision_penalty,
        weight=-10.0,
        params={
            "left_asset_cfg": SceneEntityCfg("robot", body_names=MISSING),
            "right_asset_cfg": SceneEntityCfg("robot", body_names=MISSING),
            "threshold": 0.05,
            "sharpness": 50.0,
        },
    )
    action_rate_l2 = RewTerm(func=reach_mdp.action_rate_l2, weight=-0.001)
    left_joint_vel_l2 = RewTerm(
        func=reach_mdp.joint_vel_l2,
        weight=-0.0005,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["left_joint.*"])},
    )
    right_joint_vel_l2 = RewTerm(
        func=reach_mdp.joint_vel_l2,
        weight=-0.0005,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["right_joint.*"])},
    )


##
# Terminations.
##


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=reach_mdp.time_out, time_out=True)


##
# Env cfg.
##


@configclass
class DualPiperTeacherEnvCfg(ManagerBasedRLEnvCfg):
    scene: DualPiperTeacherSceneCfg = DualPiperTeacherSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self):
        self.decimation = 2
        self.sim.render_interval = self.decimation
        self.episode_length_s = 20.0
        self.viewer.eye = (3.5, 3.5, 3.5)
        self.sim.dt = 1.0 / 60.0
