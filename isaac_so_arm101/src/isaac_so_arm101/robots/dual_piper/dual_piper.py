from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

TEMPLATE_ASSETS_DATA_DIR = Path(__file__).resolve().parent

##
# Configuration
##

DUAL_PIPER_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=True,
        merge_fixed_joints=False,
        replace_cylinders_with_capsules=True,
        asset_path=f"{TEMPLATE_ASSETS_DATA_DIR}/dual_piper.urdf",
        activate_contact_sensors=False,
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
        # Elbow-up init for both arms (same as single-arm piper.py — avoids the
        # wrist-singular all-zeros pose).
        joint_pos={
            "left_joint1": -1.0,
            "left_joint2": 0.8,
            "left_joint3": -1.2,
            "left_joint4": 0.0,
            "left_joint5": -0.6,
            "left_joint6": 0.0,
            "right_joint1": 0.0,
            "right_joint2": 0.8,
            "right_joint3": -1.2,
            "right_joint4": 0.0,
            "right_joint5": -0.6,
            "right_joint6": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    actuators={
        "left_arm": ImplicitActuatorCfg(
            joint_names_expr=["left_joint.*"],
            effort_limit_sim=25.0,
            velocity_limit_sim=1.5,
            stiffness={
                "left_joint1": 200.0,
                "left_joint2": 170.0,
                "left_joint3": 120.0,
                "left_joint4": 80.0,
                "left_joint5": 50.0,
                "left_joint6": 20.0,
            },
            damping={
                "left_joint1": 100.0,
                "left_joint2": 60.0,
                "left_joint3": 70.0,
                "left_joint4": 24.0,
                "left_joint5": 20.0,
                "left_joint6": 10.0,
            },
        ),
        "right_arm": ImplicitActuatorCfg(
            joint_names_expr=["right_joint.*"],
            effort_limit_sim=25.0,
            velocity_limit_sim=1.5,
            stiffness={
                "right_joint1": 200.0,
                "right_joint2": 170.0,
                "right_joint3": 120.0,
                "right_joint4": 80.0,
                "right_joint5": 50.0,
                "right_joint6": 20.0,
            },
            damping={
                "right_joint1": 100.0,
                "right_joint2": 60.0,
                "right_joint3": 70.0,
                "right_joint4": 24.0,
                "right_joint5": 20.0,
                "right_joint6": 10.0,
            },
        ),
    },
    soft_joint_pos_limit_factor=0.9,
)
