"""STAGE 1 / v5-R — the 26-D actor observation and the 13-D critic supplement (§5.1, §5.5).

    ACTOR  (policy group, 26-D)          CRITIC (policy + critic groups, 39-D)
      1  right_q_norm            (6)       + true_target_pos_rightbase   (3)
      2  right_qdot_norm         (6)       + true_ee_to_target_rightbase (3)
      3  right_last_action       (6)       + inter_arm_min_distance      (1)
      4  target_pos_rightbase    (3)       + left_q_norm                 (6)
      5  ee_to_target            (3)
      6  staleness               (1)
      7  confidence              (1)

**No left-arm term of any kind reaches the actor.** That is the whole point of the
exercise (P0.2: left proprioception alone explains 68.5%/95.6% of the frozen-teacher gap,
position-dominant, velocity contributing -10.5%).

THE ADAPTER
-----------
`adapter_estimate_to_rightbase` is the ONLY frame composition in this module, and it is
deliberately one four-line function with no dependency on anything above it. Today its
input is the parametric estimate in world frame; when the real §7.1 adapter exists its
input becomes `point_cam` composed through `FK(left_q) @ T_link6_cam`, and **nothing else
in this file changes**. The contract test
`contract/tests/test_stage0_contract.py::test_invariant_2_...` records that the real
adapter does not exist yet and that §7.2 step 4 is a recommended change from the status
quo; this is the minimal version of step 4 only.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import combine_frame_transforms, subtract_frame_transforms

from isaac_so_arm101.bridge import q_to_normalised

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import ObservationTermCfg

#: §5.1 term 2 normalises q̇ by the deployment clamp so the range is ~[-1, 1].
QDOT_NORM = 0.15


# --------------------------------------------------------------------- the adapter


def adapter_estimate_to_rightbase(
    asset: Articulation, base_body_id: int, point_w: torch.Tensor
) -> torch.Tensor:
    """THE ADAPTER (minimal form). A world-frame point -> the `right_base_link` frame.

    §7.2 step 4. Isolated so the real perception adapter can replace its INPUT without
    touching any observation term: this function only ever needs to know where
    `right_base_link` is.
    """
    return subtract_frame_transforms(
        asset.data.body_pos_w[:, base_body_id],
        asset.data.body_quat_w[:, base_body_id],
        point_w,
    )[0]


def _q_norm(asset: Articulation, joint_ids: Sequence[int]) -> torch.Tensor:
    """`(q - c)/s` over the 0.9 envelope, via D1's own map -- no second copy.

    `c` and `s` come from `soft_joint_pos_limits`, exactly as
    `NormalisedJointPositionAction` derives them, so the actor's term 1 is in the SAME
    coordinates as its action and `a = q_norm` means hold.
    """
    soft = asset.data.soft_joint_pos_limits[:, joint_ids, :]
    c = 0.5 * (soft[..., 0] + soft[..., 1])
    s = 0.5 * (soft[..., 1] - soft[..., 0])
    return q_to_normalised(asset.data.joint_pos[:, joint_ids], c, s)


# ------------------------------------------------------------------ actor terms


def right_q_norm(
    env: "ManagerBasedRLEnv", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Term 1 (6). The state the action lives in."""
    return _q_norm(env.scene[asset_cfg.name], asset_cfg.joint_ids)


def right_qdot_norm(
    env: "ManagerBasedRLEnv", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Term 2 (6). `q̇ / 0.15` -- normalised by the deployment clamp."""
    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.joint_vel[:, asset_cfg.joint_ids] / QDOT_NORM


def target_pos_rightbase(
    env: "ManagerBasedRLEnv",
    base_body_name: str = "right_base_link",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Term 4 (3). The ESTIMATE -- never the truth -- expressed in `right_base_link`.

    Reads the delayed estimate `estimated_target_position` published as
    `env.dp_target_estimator.output_estimate`, so this term MUST be declared after it.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    bid = asset.body_names.index(base_body_name)
    return adapter_estimate_to_rightbase(
        asset, bid, env.dp_target_estimator.output_estimate
    )


def ee_to_target_rightbase(
    env: "ManagerBasedRLEnv",
    ee_body_name: str = "right_link6",
    base_body_name: str = "right_base_link",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Term 5 (3). Estimate minus the `right_link6` **ORIGIN**, in `right_base_link`.

    §7.2 step 5 / §7.7 invariant 3: the origin, **never** `ee_position()`, which adds a
    20 cm gripper-TCP offset. `body_pos_w` is the link origin by definition; the contract
    test asserts the two differ by exactly 0.20 m so this cannot silently regress.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    bid = asset.body_names.index(base_body_name)
    ee_w = asset.data.body_pos_w[:, asset.body_names.index(ee_body_name)]
    target_b = adapter_estimate_to_rightbase(
        asset, bid, env.dp_target_estimator.output_estimate
    )
    return target_b - adapter_estimate_to_rightbase(asset, bid, ee_w)


class target_confidence(ManagerTermBase):
    """Term 7 (1). **PROVISIONAL** stand-in for P1's learned confidence (§4.2).

    FORMULA, stated exactly::

        confidence = 0                                if never fresh this episode
                   = exp(-staleness / decay_steps)    otherwise        (decay_steps = 10)

    `staleness` is the estimator's own DELAYED, UNCAPPED step count, i.e. the same state
    that drives the estimate, so availability of the estimate and its stated confidence
    can never disagree. Fresh -> exactly 1.0.

    WHY NOT `1 - staleness_norm`. That would make term 7 an affine function of term 6 and
    therefore carry no information at all. Two things separate them here: term 6 is
    `min(s, 30)/30` and **saturates** at 30 steps, whereas this keeps decaying; and the
    exponential resolves the first few stale steps far more finely than a linear ramp.
    The pre-acquisition regime is also distinguished (exactly 0, versus exp(-3) = 0.0498
    for a merely-30-step-stale estimate), which a decay alone would conflate.

    **This is a stand-in, not a design commitment.** P1's real confidence is specified as
    a calibrated estimate of the target's VISIBLE FRACTION -- a quantity this env has no
    notion of, because the parametric contract has no partial occlusion, only a two-state
    Markov chain. What this term reproduces faithfully is the *interface*: a [0,1] scalar,
    always defined, monotone in estimate quality, that makes "do not commit yet"
    expressible. It is observation-only and **nothing thresholds it** -- §7.4 reserves the
    single permitted threshold for `tau_detect`, which does not exist yet.
    """

    def __init__(self, cfg: "ObservationTermCfg", env: "ManagerBasedRLEnv"):
        super().__init__(cfg, env)
        self._ever_fresh = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        self._ever_fresh[slice(None) if env_ids is None else env_ids] = False
        return {}

    def __call__(
        self, env: "ManagerBasedRLEnv", decay_steps: float = 10.0
    ) -> torch.Tensor:
        s = env.dp_target_estimator.output_staleness
        self._ever_fresh |= s == 0
        conf = torch.where(
            self._ever_fresh, torch.exp(-s / decay_steps), torch.zeros_like(s)
        )
        log = env.extras.setdefault("log", {})
        log["Metrics/v5r/confidence_mean"] = conf.mean()
        log["Metrics/v5r/frac_fresh"] = (s == 0).float().mean()
        log["Metrics/v5r/frac_prior_regime"] = (~self._ever_fresh).float().mean()
        return conf.unsqueeze(-1)


# ----------------------------------------------------------------- critic terms


def true_target_pos_rightbase(
    env: "ManagerBasedRLEnv",
    command_name: str = "right_ee_pose",
    base_body_name: str = "right_base_link",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Critic (3). The TRUE commanded target in `right_base_link`. Never the actor's."""
    asset: Articulation = env.scene[asset_cfg.name]
    true_w, _ = combine_frame_transforms(
        asset.data.root_pos_w,
        asset.data.root_quat_w,
        env.command_manager.get_command(command_name)[:, :3],
    )
    bid = asset.body_names.index(base_body_name)
    return adapter_estimate_to_rightbase(asset, bid, true_w)


def true_ee_to_target_rightbase(
    env: "ManagerBasedRLEnv",
    command_name: str = "right_ee_pose",
    ee_body_name: str = "right_link6",
    base_body_name: str = "right_base_link",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Critic (3). Removes estimate noise from the value target -- §5.5's main purpose."""
    asset: Articulation = env.scene[asset_cfg.name]
    bid = asset.body_names.index(base_body_name)
    ee_w = asset.data.body_pos_w[:, asset.body_names.index(ee_body_name)]
    return true_target_pos_rightbase(
        env, command_name, base_body_name, asset_cfg
    ) - adapter_estimate_to_rightbase(asset, bid, ee_w)


def left_q_norm(
    env: "ManagerBasedRLEnv", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Critic (6). **The single most important line in §5.5: left-arm state is CRITIC-ONLY.**

    The left arm is an exogenous disturbance during training; the critic may attribute
    reward variance to it. The actor may not see it -- that is the entire mechanism of the
    P0.2 failure.
    """
    return _q_norm(env.scene[asset_cfg.name], asset_cfg.joint_ids)


# ------------------------------------------------------------------ diagnostics


def v5r_diagnostics(
    env: "ManagerBasedRLEnv",
    command_name: str = "right_ee_pose",
    ee_body_name: str = "right_link6",
    left_asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Logging-only; returns a zero scalar. Same obs-term hook v4a_metrics documents.

    `left_link_near_target_frac` exists because §5.7 randomises the left posture anchor
    over the WHOLE 0.9 envelope, which permits episodes where the left arm physically
    occupies the right arm's target box. That would make the reach unachievable through
    no fault of the policy, and it is the first thing to check if metric 2 or 3 fails.
    Measured rather than assumed -- and NOT designed out, because the spec pre-registers
    the full envelope.
    """
    asset: Articulation = env.scene[left_asset_cfg.name]
    true_w, _ = combine_frame_transforms(
        asset.data.root_pos_w,
        asset.data.root_quat_w,
        env.command_manager.get_command(command_name)[:, :3],
    )
    left_pos = asset.data.body_pos_w[:, left_asset_cfg.body_ids, :]
    d_left_target = (left_pos - true_w.unsqueeze(1)).norm(dim=-1).min(dim=1).values
    ee_w = asset.data.body_pos_w[:, asset.body_names.index(ee_body_name)]

    log = env.extras.setdefault("log", {})
    log["Metrics/v5r/ee_error_true"] = (ee_w - true_w).norm(dim=-1).mean()
    log["Metrics/v5r/success_at_3cm"] = ((ee_w - true_w).norm(dim=-1) < 0.03).float().mean()
    log["Metrics/v5r/left_link_min_dist_to_target"] = d_left_target.mean()
    log["Metrics/v5r/left_link_near_target_frac"] = (d_left_target < 0.15).float().mean()
    return torch.zeros(env.num_envs, 1, device=env.device)
