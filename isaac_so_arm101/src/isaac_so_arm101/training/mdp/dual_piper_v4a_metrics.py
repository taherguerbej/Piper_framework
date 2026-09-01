"""v4a acceptance metrics — logging only, zero MDP effect.

These are the numbers v4a is judged on (task spec §5). The payload goes into
``env.extras["log"]``, which rsl-rl averages per iteration — the same channel
the v3 estimator diagnostics already use.

Wiring: this is an OBSERVATION term in its own ``metrics`` group, NOT a reward
term and NOT part of the 51D policy group. Two IsaacLab facts force that choice,
both verified in source:

1. ``RewardManager.compute`` skips any term whose weight is 0.0 ("kind of a
   micro-optimization") — so a weight-0 reward term is never called at all and
   logs nothing. A weight-0 reward term is not a usable logging hook here.
2. ``ManagerBasedRLEnv._reset_idx`` does ``self.extras["log"] = dict()``,
   REPLACING the dict. It runs after the reward manager but before the final
   ``observation_manager.compute()``, so anything a reward term wrote is
   discarded on every step where an env resets. Observation terms run last and
   survive. This is why the v3 estimator's diagnostics work from an obs term.

The group returns a single zero scalar per env; ``obs_groups`` never references
it, and rsl_rl's ``resolve_obs_groups`` ignores groups it was not pointed at, so
the policy still sees exactly the 51D group and nothing else.

Caveat, stated rather than hidden: running after ``_reset_idx`` means that on a
step where envs reset, those envs contribute freshly-reset state and a zeroed
action to that step's averages. Episodes are 720 policy steps, so this touches
roughly 1 step in 720 and is far below the noise on these metrics.

Metric definitions follow the spec:
  max_abs_action / mean_abs_action      -- proves the +/-1 clamp is live
  frac_steps_outside_soft_envelope      -- per arm, against soft_joint_pos_limits
  mean_commanded_joint_vel              -- |scale * a| / policy_dt
  frac_steps_over_015_rad_s             -- against the deployment clamp
  action_sign_reversal_rate             -- limit-cycle proxy, needs a 2-step buffer
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import ObservationTermCfg

# The deployment bridge clamps every joint at this rate. It is the constant the
# whole of v4a is built around, so it is named here rather than inlined.
DEPLOY_VEL_CLAMP_RAD_S = 0.15


class v4a_metrics(ManagerTermBase):
    """Compute and log the v4a acceptance metrics. Returns a zero scalar per env.

    Args:
        left_asset_cfg / right_asset_cfg: per-arm joint selections.
        left_action_name / right_action_name: action-term names, used to read
            the *processed* actions (= scale * a for a relative-position term)
            and the raw action for the clamp and sign-reversal metrics.
    """

    def __init__(self, cfg: "ObservationTermCfg", env: "ManagerBasedRLEnv"):
        super().__init__(cfg, env)
        N, dev = self.num_envs, self.device
        dim = env.action_manager.total_action_dim
        # Two-step action history for the sign-reversal rate. Seeded at zero,
        # which makes the first two steps of an episode report "no reversal"
        # rather than a spurious one.
        self._a_prev = torch.zeros(N, dim, device=dev)
        self._a_prev2 = torch.zeros(N, dim, device=dev)

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        if env_ids is None:
            env_ids = slice(None)
        self._a_prev[env_ids] = 0.0
        self._a_prev2[env_ids] = 0.0
        return {}

    def __call__(
        self,
        env: "ManagerBasedRLEnv",
        left_asset_cfg: SceneEntityCfg,
        right_asset_cfg: SceneEntityCfg,
        left_action_name: str = "left_arm_action",
        right_action_name: str = "right_arm_action",
    ) -> torch.Tensor:
        asset: Articulation = env.scene[left_asset_cfg.name]
        log = env.extras.setdefault("log", {})
        p = "Metrics/v4a/"

        # --- action magnitude: the clamp check -----------------------------
        # env.action_manager.action is what the env actually received, i.e.
        # AFTER RslRlVecEnvWrapper's clamp. If clip_actions is wired correctly
        # this can never exceed 1.
        a = env.action_manager.action
        log[p + "max_abs_action"] = a.abs().max()
        log[p + "mean_abs_action"] = a.abs().mean()

        # --- soft joint envelope, per arm ----------------------------------
        # Fraction of steps where ANY joint of the arm sits outside the 0.9
        # envelope. This is the quantity the deployment bridge mirrors.
        soft = asset.data.soft_joint_pos_limits
        q = asset.data.joint_pos
        for name, acfg in (("left", left_asset_cfg), ("right", right_asset_cfg)):
            ids = acfg.joint_ids
            outside = (q[:, ids] < soft[:, ids, 0]) | (q[:, ids] > soft[:, ids, 1])
            log[p + f"frac_steps_outside_soft_envelope_{name}"] = (
                outside.any(dim=1).float().mean()
            )
            # How far outside, when outside — a fraction alone hides severity.
            excess = (soft[:, ids, 0] - q[:, ids]).clamp(min=0.0) + (
                q[:, ids] - soft[:, ids, 1]
            ).clamp(min=0.0)
            log[p + f"soft_envelope_excess_{name}"] = excess.sum(dim=1).mean()

        # --- commanded joint velocity vs the deployment clamp --------------
        # processed_actions of a RelativeJointPositionAction is exactly the
        # commanded increment (scale * a), so dividing by the policy period
        # gives the rate the deployment bridge would be asked to execute.
        dt = env.step_dt
        cmd_incr = torch.cat(
            [
                env.action_manager.get_term(left_action_name).processed_actions,
                env.action_manager.get_term(right_action_name).processed_actions,
            ],
            dim=1,
        )
        cmd_vel = cmd_incr.abs() / dt
        log[p + "mean_commanded_joint_vel"] = cmd_vel.mean()
        log[p + "max_commanded_joint_vel"] = cmd_vel.max()
        log[p + "frac_steps_over_015_rad_s"] = (
            (cmd_vel > DEPLOY_VEL_CLAMP_RAD_S).any(dim=1).float().mean()
        )
        # The realised velocity is not the commanded one (the PD lags), and it
        # is what the hardware actually sees, so track it too.
        jv = asset.data.joint_vel.abs()
        log[p + "mean_measured_joint_vel"] = jv.mean()
        log[p + "frac_steps_measured_over_015_rad_s"] = (
            (jv > DEPLOY_VEL_CLAMP_RAD_S).any(dim=1).float().mean()
        )

        # --- action sign reversal: the limit-cycle proxy -------------------
        # (a_t - a_{t-1}) . (a_{t-1} - a_{t-2}) < 0, per joint, averaged.
        d1 = a - self._a_prev
        d2 = self._a_prev - self._a_prev2
        log[p + "action_sign_reversal_rate"] = ((d1 * d2) < 0).float().mean()
        self._a_prev2 = self._a_prev.clone()
        self._a_prev = a.clone()

        return torch.zeros(self.num_envs, 1, device=self.device)
