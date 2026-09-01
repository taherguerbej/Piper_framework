"""Dual-arm active-perception training stack.

Stage 1 — privileged teacher (state-based PPO). Stages 2-4 (DAgger student,
DINOv2 backbone, OSCBF deployment) will land here later.
"""

import gymnasium as gym

from . import agents

gym.register(
    id="Isaac-Dual-Piper-Teacher-Reach-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dual_piper_teacher_joint_pos_env_cfg:DualPiperTeacherJointPosEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DualPiperTeacherPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Dual-Piper-Teacher-Reach-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dual_piper_teacher_joint_pos_env_cfg:DualPiperTeacherJointPosEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DualPiperTeacherPPORunnerCfg",
    },
    disable_env_checker=True,
)

##
# Vision scene — v3 env + rendered wrist camera + visible target sphere. The
# observation space is unchanged (51D), so a frozen v3 checkpoint runs here as-is;
# the camera exists only as a sensor for perception-student data collection.
# Custom entry point: the env syncs the target sphere to the command pose before
# each render (see dual_piper_vision_env_cfg.DualPiperVisionEnv).
##

gym.register(
    id="Isaac-Dual-Piper-Reach-Vision-v0",
    entry_point=f"{__name__}.dual_piper_vision_env_cfg:DualPiperVisionEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dual_piper_vision_env_cfg:DualPiperVisionEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DualPiperTeacherPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Dual-Piper-Reach-Vision-Play-v0",
    entry_point=f"{__name__}.dual_piper_vision_env_cfg:DualPiperVisionEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dual_piper_vision_env_cfg:DualPiperVisionEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DualPiperTeacherPPORunnerCfg",
    },
    disable_env_checker=True,
)

##
# v4a — constraint-faithful delta-position policy. Registered alongside v3, which
# stays intact: the action semantics differ, so a v3 checkpoint must never be
# resumed into these.
##

gym.register(
    id="Isaac-Dual-Piper-Delta-Reach-v4a",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dual_piper_delta_v4a_env_cfg:DualPiperDeltaV4aEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DualPiperDeltaV4aPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Dual-Piper-Delta-Reach-Play-v4a",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dual_piper_delta_v4a_env_cfg:DualPiperDeltaV4aEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DualPiperDeltaV4aPPORunnerCfg",
    },
    disable_env_checker=True,
)

##
# STAGE 1 — v5-R, the reacher. Right arm on the D1 normalised action space and the D2
# bridge plant; left arm exogenous (P0.2 sources). Action semantics differ from BOTH v3
# and v4a, so no checkpoint from either may ever be resumed into this.
##

gym.register(
    id="Isaac-Dual-Piper-Reach-v5R",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dual_piper_v5r_env_cfg:DualPiperV5REnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DualPiperV5RPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    # STAGE 1b -- the single-variable action_l2 sweep (-0.01 -> -0.05). Separate task id
    # so the Stage 1 config stays byte-identical and independently re-runnable.
    id="Isaac-Dual-Piper-Reach-v5R-a05",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dual_piper_v5r_env_cfg:DualPiperV5RA05EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DualPiperV5RA05PPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    # STAGE 1c-weight -- command_lead weight -1.0 -> -5.0, hinge unchanged.
    id="Isaac-Dual-Piper-Reach-v5R-cw",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dual_piper_v5r_env_cfg:DualPiperV5RCWeightEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DualPiperV5RCWeightPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    # STAGE 1c-hinge -- command_lead hinge 0.10 -> 0.04 rad, weight unchanged.
    id="Isaac-Dual-Piper-Reach-v5R-ch",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dual_piper_v5r_env_cfg:DualPiperV5RCHingeEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DualPiperV5RCHingePPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    # STAGE 1d -- Stage 1 baseline plus the logging-only j5 distribution probe.
    id="Isaac-Dual-Piper-Reach-v5R-probe",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dual_piper_v5r_env_cfg:DualPiperV5RProbeEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DualPiperV5RProbePPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    # STAGE 1e -- Stage 1 baseline with |a_j5| <= 0.7. Diagnostic.
    id="Isaac-Dual-Piper-Reach-v5R-j5clip",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dual_piper_v5r_env_cfg:DualPiperV5RJ5ClipEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DualPiperV5RJ5ClipPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    # STAGE 1f -- 1e plus the per-joint posture penalty on j5/j6.
    id="Isaac-Dual-Piper-Reach-v5R-posture",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dual_piper_v5r_env_cfg:DualPiperV5RPostureEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DualPiperV5RPosturePPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    # THE STANDARD v5-R reacher, adopted 2026-08-25 (Stage 1g). Same config as
    # ...-j5clip; a stable id so new work does not depend on a stage-numbered one.
    id="Isaac-Dual-Piper-Reach-v5R-standard",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dual_piper_v5r_env_cfg:DualPiperV5RStandardEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DualPiperV5RJ5ClipPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Dual-Piper-Reach-Play-v5R",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dual_piper_v5r_env_cfg:DualPiperV5REnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DualPiperV5RPPORunnerCfg",
    },
    disable_env_checker=True,
)

##
# STAGE 3 — v5-S, the searcher. LEFT arm on the D1 normalised action space and the D2
# bridge plant; RIGHT arm exogenous (randomised reach targets). The mirror image of v5-R:
# the observation is 23-D/29-D and the action commands `left_joint1..6`, so NO checkpoint
# from v3, v4a or v5-R may ever be resumed into this.
##

gym.register(
    id="Isaac-Dual-Piper-Search-v5S",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dual_piper_v5s_env_cfg:DualPiperV5SEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DualPiperV5SPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    id="Isaac-Dual-Piper-Search-Play-v5S",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dual_piper_v5s_env_cfg:DualPiperV5SEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DualPiperV5SPPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    # STAGE 3f -- single-variable diagnostic: left-arm velocity_limit_sim 0.15 -> 1.5.
    id="Isaac-Dual-Piper-Search-v5S-vel15",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dual_piper_v5s_env_cfg:DualPiperV5SVel15EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DualPiperV5SVel15PPORunnerCfg",
    },
    disable_env_checker=True,
)

gym.register(
    # THE STANDARD v5-S searcher, adopted 2026-08-29 (Stage 3h). Env cfg is the Stage 3
    # baseline UNCHANGED; the standard-defining variable is the 400-iteration training
    # length, which lives in the runner cfg. The stage-numbered id keeps 1500 iterations
    # so Stage 3e stays reproducible; new work should use this id.
    id="Isaac-Dual-Piper-Search-v5S-standard",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.dual_piper_v5s_env_cfg:DualPiperV5SEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DualPiperV5SStandardPPORunnerCfg",
    },
    disable_env_checker=True,
)
