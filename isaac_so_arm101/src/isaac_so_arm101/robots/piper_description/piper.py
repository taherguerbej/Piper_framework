from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

TEMPLATE_ASSETS_DATA_DIR = Path(__file__).resolve().parent

##
# Configuration
##

PIPER_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=True,
        replace_cylinders_with_capsules=True,
        asset_path=f"{TEMPLATE_ASSETS_DATA_DIR}/piper.urdf",
        activate_contact_sensors=False, # set as false while waiting for capsule implementation
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=0,
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        rot=(1.0, 0.0, 0.0, 0.0),
        # EDIT: non-singular elbow-up init. The all-zeros pose is wrist-singular
        # (condition number ~28k); with use_default_offset=True in the action cfg,
        # action=0 maps exactly to the default pose, so the policy would start
        # every episode anchored to a singularity. Elbow-up family: condition ~87.
        joint_pos={
            "joint1": 0.0,
            "joint2": 0.8,
            "joint3": -1.2,
            "joint4": 0.0,
            "joint5": -0.6,
            "joint6": 0.0,
        },
        # Set initial joint velocities to zero
        joint_vel={".*": 0.0},
    ),
    actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=["joint.*"],
                # EDIT: switched to *_sim parameter names. The Isaac Lab deprecation
                # warning confirmed the old 'velocity_limit' was NOT applied by
                # implicit actuators -- the policy was training with no joint-speed
                # cap. velocity_limit_sim=1.5 rad/s is now actually enforced, which
                # matters for sim-to-real: the hardware OSCBF velocity bridge will
                # cap joint speeds, so the policy must learn under the same limit.
                effort_limit_sim=25.0,  # 稍微限制出力，防止瞬间冲击
                velocity_limit_sim=1.5,
                
                # 刚度 (Stiffness)：针对轻型臂 Piper 优化，不再追求极致硬度
                stiffness={
                    "joint1": 200.0, 
                    "joint2": 170.0,
                    "joint3": 120.0,
                    "joint4": 80.0,
                    "joint5": 50.0,
                    "joint6": 20.0,
                },
                
                # 阻尼 (Damping)：采用临界阻尼思路，比例设在 10% 左右
                damping={
                    "joint1": 100.0,
                    "joint2": 60.0,
                    "joint3": 70.0,
                    "joint4": 24.0,
                    "joint5": 20.0,
                    "joint6": 10.0,
                },
            ),
        },


    soft_joint_pos_limit_factor=0.9,
)