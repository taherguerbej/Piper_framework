"""Dual-Piper reach-on-estimated-target, v4a — constraint-faithful delta policy.

v3 trained with no representation of the deployment constraints, and it showed:
the policy emitted |a| = 10-12 against a nominal +/-1 action space, the 0.9 soft
joint envelope was inert (computed into ``soft_joint_pos_limits`` but read by no
reward, termination or observation), and nothing in training knew about the
0.15 rad/s per-joint clamp the deployment bridge applies. On hardware OSCBF then
stripped ~97% of the commanded magnitude on ~100% of steps and the closed loop
became a relay limit cycle.

v4a puts the policy inside those constraints so the filter's intervention
becomes rare:

  action     q_des = q_measured + scale * a   (was q_des = Q_DEFAULT + scale * a)
  bound      |a| <= 1, enforced by RslRlVecEnvWrapper (agent cfg clip_actions)
  scale      0.005 rad/step at 30 Hz = 0.15 rad/s, exactly the deployment clamp,
             so a fully saturated command is clamp-legal by construction
  envelope   mdp.joint_pos_limits on both arms, weight -2.0
  velocity   mdp.joint_vel_limits with soft_ratio 0.1, weight -1.0

Everything else is inherited unchanged from v3: the 51D observation group and
its noise, the estimated-target machinery, the reward funnel, the collision
penalty, decimation 2 / 30 Hz policy, and the left_joint1 reset randomization.

DEVIATION FROM THE v4a SPEC, and why:
``commands.right_ee_pose.resampling_time_range`` is raised 4.0 -> 9.0 s and
``episode_length_s`` 20.0 -> 27.0 s. The spec's budget rule was written against
the 20 s episode, but the episode was never the binding constraint — the target
resamples every 4 s, and after the first target the arm starts each hop from
wherever the previous one left it, not from Q_DEFAULT.

Measured by ``scripts/analysis/v4a_preflight_0a.py`` (512 sampled targets, 511
consecutive pairs, max-joint displacement at 0.005 rad/step and 30 Hz): a
target-to-target hop takes a median 2.36 s, p95 3.93 s, worst case 5.11 s — and
those are LOWER bounds, assuming every joint saturates toward the solution from
step 0. The worst case alone exceeds the 4 s resample period, so under v3 timing
the target would move before the arm could arrive.

The spec's rule (worst case leaves >=40% of the budget to settle) needs a 8.5 s
period; 9.0 s is the next clean value that divides 27 s into exactly 3 targets,
and leaves 43% to settle. Raising the period is what the spec's "raise
episode_length_s before raising scale" instruction is reaching for — raising
scale instead would break the clamp-legality that is the whole point of v4a
(0.0075 rad/step = 0.225 rad/s, past the 0.15 rad/s deployment clamp).

Re-run the preflight after any change to scale or timing: it cross-checks these
two constants against the measured hops and complains if they disagree.
"""

from __future__ import annotations

import isaaclab.envs.mdp as base_env_mdp
from isaaclab.envs.mdp import reset_joints_by_offset
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from isaac_so_arm101.training.mdp.dual_piper_delta_action import (
    LatchedRelativeJointPositionActionCfg,
)

from isaac_so_arm101.robots import DUAL_PIPER_CFG
from isaac_so_arm101.training import mdp as teacher_mdp
from isaac_so_arm101.training.dual_piper_teacher_env_cfg import (
    DualPiperTeacherEnvCfg,
    ORANGE_SPHERE_VIS_CFG,
)

_LEFT_LINKS_FOR_COLLISION = ["left_link3", "left_link4", "left_link5", "left_link6"]
_RIGHT_LINKS_FOR_COLLISION = ["right_link3", "right_link4", "right_link5", "right_link6"]

# --- the two numbers that define v4a -------------------------------------- #
# Per-step joint increment cap. At the 30 Hz policy rate this is exactly the
# 0.15 rad/s the deployment bridge clamps to, so |a| = 1 is the fastest legal
# command rather than a command that will be stripped by the filter.
DELTA_SCALE_RAD = 0.005

# soft_ratio for mdp.joint_vel_limits. asset.data.soft_joint_vel_limits is set
# from the ACTUATOR's velocity limit, not the URDF's: ActuatorBase resolves
# cfg.velocity_limit (unset) -> velocity_limit_sim, which DUAL_PIPER_CFG pins at
# 1.5 rad/s for both arms. The URDF's own 5.0 / 3.0 rad/s values are overridden
# and never reach this reward. So the ratio for a 0.15 rad/s effective cap is
# 0.15 / 1.5 = 0.1, uniform across all 12 joints.
VEL_SOFT_RATIO = 0.15 / 1.5


@configclass
class _V4aMetricsObsCfg(ObsGroup):
    """Logging-only observation group. Never read by the policy or the critic."""

    v4a_metrics = ObsTerm(
        func=teacher_mdp.v4a_metrics,
        params={
            "left_asset_cfg": SceneEntityCfg("robot", joint_names=["left_joint.*"]),
            "right_asset_cfg": SceneEntityCfg("robot", joint_names=["right_joint.*"]),
            "left_action_name": "left_arm_action",
            "right_action_name": "right_arm_action",
        },
    )

    def __post_init__(self):
        # No noise, ever: these are diagnostics, not policy inputs.
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class DualPiperDeltaV4aEnvCfg(DualPiperTeacherEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # --- robot, bindings: identical to v3 --------------------------- #
        robot_cfg = DUAL_PIPER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        joint_pos = dict(robot_cfg.init_state.joint_pos)
        joint_pos["left_joint1"] = -1.0
        robot_cfg = robot_cfg.replace(
            init_state=robot_cfg.init_state.replace(joint_pos=joint_pos),
        )
        # The soft envelope is now load-bearing (joint_pos_limits reads it), so
        # assert rather than assume the 0.9 factor v3 silently ignored.
        assert robot_cfg.soft_joint_pos_limit_factor == 0.9, (
            "v4a's envelope penalty is defined against the 0.9 soft limits the "
            "deployment bridge mirrors; got "
            f"{robot_cfg.soft_joint_pos_limit_factor}"
        )
        self.scene.robot = robot_cfg

        self.commands.right_ee_pose.body_name = "right_link6"
        self.commands.right_ee_pose.goal_pose_visualizer_cfg = ORANGE_SPHERE_VIS_CFG

        self.rewards.right_ee_position_tracking.params["asset_cfg"].body_names = ["right_link6"]
        self.rewards.right_ee_position_tracking_fine.params["asset_cfg"].body_names = ["right_link6"]
        self.rewards.right_ee_position_tracking_ultra.params["asset_cfg"].body_names = ["right_link6"]
        self.rewards.inter_arm_collision_penalty.params["left_asset_cfg"].body_names = _LEFT_LINKS_FOR_COLLISION
        self.rewards.inter_arm_collision_penalty.params["right_asset_cfg"].body_names = _RIGHT_LINKS_FOR_COLLISION
        self.observations.policy.inter_arm_min_distance.params["left_asset_cfg"].body_names = _LEFT_LINKS_FOR_COLLISION
        self.observations.policy.inter_arm_min_distance.params["right_asset_cfg"].body_names = _RIGHT_LINKS_FOR_COLLISION

        # --- §1: delta-position actions --------------------------------- #
        # IsaacLab's own RelativeJointPositionAction has the right formula but
        # the wrong timing: apply_action() runs inside the decimation loop, so
        # it re-reads joint_pos after the first physics substep and integrates
        # scale*a TWICE per policy step (measured: 1.03x-1.24x nominal, rising
        # with tracking quality). That doubles the effective velocity ceiling to
        # ~0.3 rad/s and voids the clamp-legality guarantee v4a exists for.
        # LatchedRelativeJointPositionAction computes q_des once per policy step
        # and holds it — see dual_piper_delta_action.py for the full argument.
        #
        # One scale for both arms. v3 used 0.5 left / 0.25 right; 0a shows the
        # two arms need near-identical joint travel (median time-to-target 4.79 s
        # left vs 4.76 s right at this scale), so the 2:1 ratio has nothing
        # behind it and is dropped.
        self.actions.left_arm_action = LatchedRelativeJointPositionActionCfg(
            asset_name="robot",
            joint_names=["left_joint.*"],
            scale=DELTA_SCALE_RAD,
            clip_action=1.0,
        )
        self.actions.right_arm_action = LatchedRelativeJointPositionActionCfg(
            asset_name="robot",
            joint_names=["right_joint.*"],
            scale=DELTA_SCALE_RAD,
            clip_action=1.0,
        )

        # --- §2: constraint representation ------------------------------ #
        # The whole point of v4a. joint_pos_limits reads soft_joint_pos_limits,
        # the same 0.9 envelope the deployment bridge mirrors.
        self.rewards.left_joint_pos_limits = RewTerm(
            func=base_env_mdp.joint_pos_limits,
            weight=-2.0,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["left_joint.*"])},
        )
        self.rewards.right_joint_pos_limits = RewTerm(
            func=base_env_mdp.joint_pos_limits,
            weight=-2.0,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["right_joint.*"])},
        )
        self.rewards.left_joint_vel_limits = RewTerm(
            func=base_env_mdp.joint_vel_limits,
            weight=-1.0,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=["left_joint.*"]),
                "soft_ratio": VEL_SOFT_RATIO,
            },
        )
        self.rewards.right_joint_vel_limits = RewTerm(
            func=base_env_mdp.joint_vel_limits,
            weight=-1.0,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=["right_joint.*"]),
                "soft_ratio": VEL_SOFT_RATIO,
            },
        )
        # Existing velocity-magnitude penalties, raised 0.0005 -> 0.002.
        self.rewards.left_joint_vel_l2.weight = -0.002
        self.rewards.right_joint_vel_l2.weight = -0.002

        # --- §5: acceptance metrics ------------------------------------- #
        # Its own observation group, deliberately NOT a reward term: the reward
        # manager skips weight-0 terms outright, and anything a reward term
        # writes into extras["log"] is discarded by _reset_idx. The policy group
        # below is untouched and still 51D; obs_groups never references
        # "metrics", so rsl-rl ignores it. See dual_piper_v4a_metrics.py.
        self.observations.metrics = _V4aMetricsObsCfg()

        # --- timing (see the deviation note in the module docstring) ----- #
        self.commands.right_ee_pose.resampling_time_range = (9.0, 9.0)
        self.episode_length_s = 27.0

        # --- unchanged from v3 ------------------------------------------ #
        self.events.randomize_left_joint1 = EventTerm(
            func=reset_joints_by_offset,
            mode="reset",
            params={
                "position_range": (-0.6, 0.6),
                "velocity_range": (0.0, 0.0),
                "asset_cfg": SceneEntityCfg("robot", joint_names=["left_joint1"]),
            },
        )


@configclass
class DualPiperDeltaV4aEnvCfg_PLAY(DualPiperDeltaV4aEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
