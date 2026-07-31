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
