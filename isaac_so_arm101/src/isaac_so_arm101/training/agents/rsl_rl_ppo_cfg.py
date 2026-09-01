"""PPO runner cfg for the dual-Piper privileged teacher (state-based MLP)."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)

# Importing this module installs, into rsl_rl itself, the per-dimension
# `Policy/noise_std_dim{i}` logging (always on; the aggregate `Policy/mean_noise_std`
# hides a single-dimension runaway) and the opt-in `RSL_RL_STD_CEILING` clamp (inert
# unless the env var is set). Stage 3i/3j found the defect; Stage 3k made it permanent
# here instead of in site-packages. Importing it is enough.
from isaac_so_arm101.rsl_rl_patches import noise_std  # noqa: F401


@configclass
class DualPiperTeacherPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 50
    experiment_name = "dual_piper_reach_est_v3"
    run_name = ""
    resume = False
    empirical_normalization = False

    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[256, 128],
        critic_hidden_dims=[256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class DualPiperDeltaV4aPPORunnerCfg(DualPiperTeacherPPORunnerCfg):
    """v4a — constraint-faithful delta-position policy.

    Same optimiser as v3 (lr 5e-4 adaptive KL, clip 0.2, 24 steps/env, 5 epochs,
    4 minibatches, gamma 0.99, lambda 0.95, MLP [256,128] ELU, init std 1.0).
    Two changes:

    - ``clip_actions = 1.0``. v3 left this at the base default of None, so
      nothing anywhere bounded the action: no clip on the action cfg, no clamp
      in JointPositionAction.apply_actions. The policy learned to emit |a| = 10+
      and the deployment filter had to strip it. RslRlVecEnvWrapper applies this
      as torch.clamp immediately before env.step, so it binds in training and in
      play alike (both scripts pass agent_cfg.clip_actions through).
    - ``entropy_coef`` 0.005 -> 0.001. v3's action std grew 1.0 -> 1.35 and never
      decayed; under a bounded action space that pressure just pins the policy
      against the clamp.
    """

    experiment_name = "dual_piper_reach_delta_v4a"
    max_iterations = 1500
    clip_actions = 1.0

    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class DualPiperV5RPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """STAGE 1 — `v5-R`, the reacher. Spec §5.6, value for value.

    ASYMMETRIC ACTOR-CRITIC. `obs_groups` maps the env's observation groups onto
    rsl_rl's algorithmic sets: the actor sees the 26-D `policy` group, the critic sees
    that plus the 13-D `critic` group = 39-D. The `metrics` group is referenced by
    neither, and `resolve_obs_groups` ignores groups it was not pointed at, so nothing
    the metrics term logs can reach a network. [VERIFIED 08-24] both
    `ActorCritic.__init__(obs, obs_groups, ...)` and `RslRlOnPolicyRunnerCfg.obs_groups`
    (`rsl_rl/rl_cfg.py:156`) exist in the installed IsaacLab v2.3.0.

    PPO FROM SCRATCH. No BC, no distillation from v3: §5.6 -- v3's actions are not
    representable in this action space at all (`q_des = Q_DEFAULT + 0.25·a` at `|a| = 11`
    puts `right_joint2` at 3.55 rad, past the 3.14 rad HARD urdf limit), so a warm start
    would inject a distribution PPO then has to unlearn.
    """

    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 50
    experiment_name = "dual_piper_reach_v5r"
    run_name = ""
    resume = False
    empirical_normalization = False
    obs_groups = {"policy": ["policy"], "critic": ["policy", "critic"]}
    clip_actions = 1.0

    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[256, 128],
        critic_hidden_dims=[256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class DualPiperV5RA05PPORunnerCfg(DualPiperV5RPPORunnerCfg):
    """STAGE 1b. Optimiser IDENTICAL to Stage 1; only `experiment_name` differs so the
    sweep's checkpoints do not land in the Stage 1 run directory."""

    experiment_name = "dual_piper_reach_v5r_a05"


@configclass
class DualPiperV5RCWeightPPORunnerCfg(DualPiperV5RPPORunnerCfg):
    """STAGE 1c-weight. Optimiser IDENTICAL to Stage 1; only `experiment_name` differs."""

    experiment_name = "dual_piper_reach_v5r_cw"


@configclass
class DualPiperV5RCHingePPORunnerCfg(DualPiperV5RPPORunnerCfg):
    """STAGE 1c-hinge. Optimiser IDENTICAL to Stage 1; only `experiment_name` differs."""

    experiment_name = "dual_piper_reach_v5r_ch"


@configclass
class DualPiperV5RProbePPORunnerCfg(DualPiperV5RPPORunnerCfg):
    """STAGE 1d. Optimiser IDENTICAL to Stage 1; only `experiment_name` differs."""

    experiment_name = "dual_piper_reach_v5r_probe"


@configclass
class DualPiperV5RJ5ClipPPORunnerCfg(DualPiperV5RPPORunnerCfg):
    """STAGE 1e. Optimiser IDENTICAL to Stage 1; only `experiment_name` differs."""

    experiment_name = "dual_piper_reach_v5r_j5clip"


@configclass
class DualPiperV5RPosturePPORunnerCfg(DualPiperV5RPPORunnerCfg):
    """STAGE 1f. Optimiser IDENTICAL to Stage 1; only `experiment_name` differs."""

    experiment_name = "dual_piper_reach_v5r_posture"


@configclass
class DualPiperV5SPPORunnerCfg(DualPiperV5RPPORunnerCfg):
    """STAGE 3 — `v5-S`, the searcher. **v5-R's optimiser, verbatim.**

    Everything inherited: 24 steps/env, gamma 0.99, lambda 0.95, entropy 0.005, lr 5e-4
    adaptive with desired_kl 0.01, clip 0.2, 5 epochs / 4 minibatches, MLP [256,128] ELU,
    init_noise_std 1.0, `clip_actions = 1.0`, and the asymmetric `obs_groups` map. Only
    `experiment_name` differs, so the searcher's checkpoints do not land in the reacher's
    run directory.

    The brief asked for v5-R's hyperparameters and one gate. STAGE0 §6 pre-registers
    `gamma = 0.995` and `entropy_coef = 0.01` for the searcher and both are DELIBERATELY
    NOT taken: the reward here is dense at every step (`camera_align_coarse` has non-zero
    gradient at every bearing), so credit assignment is local and the longer horizon buys
    nothing that would justify a second uncontrolled difference against the reacher.

    `obs_groups` is inherited unchanged and resolves to the searcher's own groups: the
    actor sees the 23-D `policy` group, the critic that plus the 6-D `critic` group = 29-D.
    The `metrics` group is referenced by neither.
    """

    experiment_name = "dual_piper_search_v5s"


@configclass
class DualPiperV5SVel15PPORunnerCfg(DualPiperV5SPPORunnerCfg):
    """STAGE 3f. Optimiser IDENTICAL to Stage 3; only `experiment_name` differs, so the
    diagnostic's checkpoints do not land in the baseline run directory."""

    experiment_name = "dual_piper_search_v5s_vel15"


@configclass
class DualPiperV5SStandardPPORunnerCfg(DualPiperV5SPPORunnerCfg):
    """THE STANDARD v5-S SEARCHER, adopted 2026-08-29 (Stage 3h).

    **The standard-defining variable is the TRAINING LENGTH, not the env config.** v5-R's
    standard was a reward change (`|a_j5| <= 0.7`) and so lived in its env cfg; v5-S's env
    cfg is the Stage 3 baseline UNCHANGED. What distinguishes the standard searcher is that
    it stops at **400 iterations**, before the collapse Stage 3e measured.

    Everything else is `DualPiperV5SPPORunnerCfg` verbatim, `experiment_name` included, so
    standard runs share the searcher's log lineage (the v5-R standard reused its stage
    runner cfg the same way). Only `max_iterations` differs from Stage 3's 1500.

    WHY 400, measured (Stage 3g, `HANDOFF_stage3g_v5s_competent_2026-08-29.md`):

        in_view_frac (Metrics/v5s/in_view_frac)   iter 377 peak 0.7613   iter 1499 0.3150
        gate ratio, moving/static, bar >= 0.95    @399  1.0379 PASS      @1499 0.9199 FAIL
        in_view_frac STATIC, held-out seed 12345  @399  0.7786           @1499 0.4495
        bearing error mean                        @399  35.0 deg         @1499 72.3 deg

    The 400 was fixed as a LENGTH from the recorded collapse onset before the run existed;
    it is not a post-hoc pick among checkpoints. Training is bit-deterministic at seed 0 on
    this rig (all 400 overlapping `in_view_frac` values identical to the 1500-iteration
    run), so re-running the standard reproduces the shipped checkpoint exactly.

    The historical id keeps `max_iterations = 1500` so Stage 3e remains reproducible.
    """

    max_iterations = 400
