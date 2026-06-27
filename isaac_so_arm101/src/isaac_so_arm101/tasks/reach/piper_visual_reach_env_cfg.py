import isaaclab.sim as sim_utils
import isaaclab_tasks.manager_based.manipulation.reach.mdp as mdp
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from isaac_so_arm101.tasks.reach.mdp.visual_obs import target_in_camera
from isaac_so_arm101.tasks.reach.piper_joint_pos_env_cfg import Piper_ReachEnvCfg

##
# Orange sphere marker — replaces the default frame-axes visualiser
# so the reach target is visible to the camera as a single-colour blob.
##

ORANGE_SPHERE_VIS_CFG = VisualizationMarkersCfg(
    prim_path="/Visuals/Command/goal_pose",
    markers={
        "sphere": sim_utils.SphereCfg(
            radius=0.03,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.5, 0.0)),
        ),
    },
)


##
# Observations — existing 25-D vector + 3-D camera-based target detection
##


@configclass
class VisualObservationsCfg:
    """Observation config that appends camera target obs to the base reach obs."""

    @configclass
    class PolicyCfg(ObsGroup):
        # --- original 25-D terms (order preserved) ---
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        pose_command = ObsTerm(func=mdp.generated_commands, params={"command_name": "ee_pose"})
        actions = ObsTerm(func=mdp.last_action)
        # --- new 3-D camera target term ---
        camera_target = ObsTerm(
            func=target_in_camera,
            params={"sensor_cfg": SceneEntityCfg("zed_cam"), "command_name": "ee_pose"},
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


##
# Environment configuration
##


@configclass
class PiperVisualReachEnvCfg(Piper_ReachEnvCfg):
    """Piper reach with ZED camera and vision-based target detection (28-D obs)."""

    observations: VisualObservationsCfg = VisualObservationsCfg()

    def __post_init__(self):
        super().__post_init__()

        # --- ZED camera ---
        # Fixed joints are merged by the URDF converter (merge_fixed_joints=True),
        # so zed_left_camera_frame_optical doesn't exist as a prim. We spawn the
        # camera under link6 and apply the composed transform:
        #   link6 → zed_camera_link → zed_camera_center → zed_left_camera_frame
        #         → zed_left_camera_frame_optical
        # HFOV ≈ 110° via focal_length=7.34 with default horizontal_aperture=20.955
        self.scene.zed_cam = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/link6/zed_cam",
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

        # --- replace frame-axes goal marker with an orange sphere ---
        self.commands.ee_pose.goal_pose_visualizer_cfg = ORANGE_SPHERE_VIS_CFG

        # camera rendering is the dominant VRAM cost — keep env count low.
        # Bump cautiously after watching `nvidia-smi`; 512 OOMs on consumer GPUs.
        self.scene.num_envs = 64
        self.scene.env_spacing = 3.0


@configclass
class PiperVisualReachEnvCfg_PLAY(PiperVisualReachEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.scene.env_spacing = 3.0
        self.observations.policy.enable_corruption = False
