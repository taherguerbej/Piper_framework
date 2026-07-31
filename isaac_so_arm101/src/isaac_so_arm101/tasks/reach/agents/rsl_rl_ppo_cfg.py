# Copyright (c) 2024-2025, Muammer Bay (LycheeAI), Louis Le Lay
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)

# Importing this module registers RGBDActorCritic in rsl_rl's runner namespace
# so the runner can resolve class_name="RGBDActorCritic" via eval().
from . import rgbd_actor_critic  # noqa: F401


@configclass
class ReachPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 550
    save_interval = 50
    experiment_name = "piper_reach"
    run_name = ""
    resume = False
    empirical_normalization = False
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[64, 64],
        critic_hidden_dims=[64, 64],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=8,
        num_mini_batches=4,
        learning_rate=1.0e-2,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class DualPiperVisualPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO runner for the dual-Piper visual reach task with CNN policy.

    Two obs groups arrive from the env:
      - "policy": 36-D proprioception (concatenated)
      - "image":  RGBD tensor (N, 60, 96, 4)

    The RGBDActorCritic routes 'image' through a CNN encoder (→ 64-D),
    concatenates with 'policy', then feeds the [256, 128] actor/critic MLPs.
    """

    num_steps_per_env = 24
    max_iterations = 550
    save_interval = 50
    experiment_name = "dual_piper_visual_reach_cnn"
    run_name = ""
    resume = False
    empirical_normalization = False  # bridged → actor/critic_obs_normalization=False

    obs_groups = {
        "policy": ["policy", "image"],
        "critic": ["policy", "image"],
    }

    policy = RslRlPpoActorCriticCfg(
        class_name="RGBDActorCritic",
        init_noise_std=1.0,
        actor_hidden_dims=[256, 128],
        critic_hidden_dims=[256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,  # CNN policies want a lower LR than the MLP-only cfg
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )