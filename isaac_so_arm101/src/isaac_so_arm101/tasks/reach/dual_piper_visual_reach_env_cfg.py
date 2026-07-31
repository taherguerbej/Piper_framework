"""Dual-Piper visual reach.

Asymmetric setup:
  - LEFT arm  (Arm A, "camera arm"):  carries the ZED camera, may learn to
    reposition for a better view.
  - RIGHT arm (Arm B, "task arm"):    reaches the target using camera input
    from the left arm.

Single visual obs: orange-sphere centroid + depth from the left arm's camera.
No privileged target pose in the observation.

Inter-arm collision is penalised via a soft distance-based term (no contact
sensors; see mdp/dual_piper_rewards.py for rationale).
"""

import math
from dataclasses import MISSING

import isaaclab.sim as sim_utils
import isaaclab_tasks.manager_based.manipulation.reach.mdp as base_mdp
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ActionTermCfg as ActionTerm
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import isaac_so_arm101.tasks.reach.mdp as mdp


##
# Marker — orange sphere so the camera-detection pipeline has a single-colour blob.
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
# Scene
##


@configclass
class DualPiperVisualReachSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )

    robot: ArticulationCfg = MISSING  # set by the joint-pos child config

    # ZED camera mounted on the LEFT arm's link6 — added in __post_init__ so
    # we can use {ENV_REGEX_NS} consistently.
    zed_cam: CameraCfg = MISSING

    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0),
    )


##
# Commands — single target for the right arm only.
##


@configclass
class CommandsCfg:
    right_ee_pose = mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name=MISSING,  # bound in the joint-pos child config
        resampling_time_range=(4.0, 4.0),
        debug_vis=True,
        # Right-arm workspace: forward in +X, on its own (-Y) side, table-ish height.
        # Constrained narrow so the target stays in the left camera's frustum.
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(0.25, 0.40),
            pos_y=(-0.30, -0.05),
            pos_z=(0.25, 0.45),
            roll=(-math.pi / 6, math.pi / 6),
            pitch=(3 * math.pi / 2, 3 * math.pi / 2),
            yaw=(8 * math.pi / 9, 10 * math.pi / 9),
        ),
    )


##
# Actions — two joint-position terms, one per arm.
##


@configclass
class ActionsCfg:
    left_arm_action: ActionTerm = MISSING
    right_arm_action: ActionTerm = MISSING


##
# Observations — 39-D flat: 6 × (joint_pos, joint_vel, last_action) × 2 arms + 3-D camera target.
##


@configclass
class ObservationsCfg:
    """Two groups:
      - 'policy': 36-D proprioception (concatenated, with noise).
      - 'image':  RGBD tensor (N, 60, 96, 4) — fed through CNN encoder in the policy.
    """

    @configclass
    class PolicyCfg(ObsGroup):
        left_joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["left_joint.*"])},
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        left_joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["left_joint.*"])},
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        left_actions = ObsTerm(func=mdp.last_action, params={"action_name": "left_arm_action"})

        right_joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["right_joint.*"])},
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        right_joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["right_joint.*"])},
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        right_actions = ObsTerm(func=mdp.last_action, params={"action_name": "right_arm_action"})

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class ImageCfg(ObsGroup):
        # Note: no noise on images — Unoise on a (H, W, 4) float tensor isn't meaningful.
        rgbd = ObsTerm(
            func=mdp.rgbd_image,
            params={"sensor_cfg": SceneEntityCfg("zed_cam"), "depth_max": 5.0},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    image: ImageCfg = ImageCfg()


##
# Events — joint reset only.
##


@configclass
class EventCfg:
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (0.5, 1.5), "velocity_range": (0.0, 0.0)},
    )


##
# Rewards.
##


@configclass
class RewardsCfg:
    # Right arm tracks the target.
    right_ee_position_tracking = RewTerm(
        func=mdp.position_command_error,
        weight=-0.5,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=MISSING),
            "command_name": "right_ee_pose",
        },
    )
    right_ee_position_tracking_fine = RewTerm(
        func=mdp.position_command_error_tanh,
        weight=0.4,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=MISSING),
            "std": 0.1,
            "command_name": "right_ee_pose",
        },
    )

    # Inter-arm collision — distance-based soft penalty.
    inter_arm_collision = RewTerm(
        func=mdp.inter_arm_collision_penalty,
        weight=-10.0,
        params={
            # body_names bound in the joint-pos child config (need URDF link names).
            "left_asset_cfg": SceneEntityCfg("robot", body_names=MISSING),
            "right_asset_cfg": SceneEntityCfg("robot", body_names=MISSING),
            "threshold": 0.05,
            "sharpness": 50.0,
        },
    )

    # (target_visible_bonus dropped — CNN handles visibility implicitly via the
    # image obs path.)

    # Action / joint-velocity regularisers, per arm.
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.0001)
    left_joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-0.0001,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["left_joint.*"])},
    )
    right_joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-0.0001,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["right_joint.*"])},
    )


##
# Terminations / curriculum.
##


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class CurriculumCfg:
    action_rate = CurrTerm(
        func=mdp.modify_reward_weight,
        params={"term_name": "action_rate", "weight": -0.005, "num_steps": 4500},
    )
    left_joint_vel = CurrTerm(
        func=mdp.modify_reward_weight,
        params={"term_name": "left_joint_vel", "weight": -0.001, "num_steps": 4500},
    )
    right_joint_vel = CurrTerm(
        func=mdp.modify_reward_weight,
        params={"term_name": "right_joint_vel", "weight": -0.001, "num_steps": 4500},
    )


##
# Environment config.
##


@configclass
class DualPiperVisualReachEnvCfg(ManagerBasedRLEnvCfg):
    scene: DualPiperVisualReachSceneCfg = DualPiperVisualReachSceneCfg(num_envs=16, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.decimation = 2
        self.sim.render_interval = self.decimation
        self.episode_length_s = 24.0
        self.viewer.eye = (3.5, 3.5, 3.5)
        self.sim.dt = 1.0 / 60.0
