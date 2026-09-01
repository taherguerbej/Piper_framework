"""STAGE 1d — iteration-resolved `right_joint5` action distribution. MEASUREMENT ONLY.

Stage 1c established that `right_joint5` sits at RMS |a| = 0.95-1.00 under FOUR
independent reward configurations (Stage 1; 1b `action_l2` x5; 1c `command_lead` weight
x5; 1c hinge repositioned to the bridge saturation point), while D1 measured that the
ENTIRE target box is reachable at |a| <= 0.636. The pre-registered
`frac_steps_lead_over_hinge` test called that a local optimum rather than a mispricing.

This term answers the one question that distinguishes the two failure shapes:

    Does the 4096-wide population EVER sample the interior basin (|a_j5| < 0.7) after
    iteration 50, even once, even transiently, even in a single env?

    * VISITS OCCUR, then are abandoned  -> the basin is reachable and is being rejected.
      That is a VALUE / CREDIT-ASSIGNMENT problem, and `init_noise_std` is not the lever.
    * NO VISITS AT ALL                  -> the basin was never sampled, so it cannot have
      been rejected. That is an EXPLORATION problem and `init_noise_std` / `entropy_coef`
      are exactly the levers.

WHY THIS IS NON-PERTURBING, and how that is verified rather than asserted
------------------------------------------------------------------------
It is an OBSERVATION term in the `metrics` group, returning a zero scalar, which
`obs_groups` never points at -- the same hook `v4a_metrics` and `v5r_diagnostics`
already use. It reads `raw_actions` and draws NO random numbers, so it consumes nothing
from any RNG stream and cannot shift the trajectory. The claim is checked empirically:
`scripts/analysis/v5r_1d_verify_identical.py` asserts the probe run reproduces Stage 1
seed 0's iteration-100 block EXACTLY (reward 52.17, ee_error 0.1074).

WHAT IS MEASURED
----------------
`raw_actions` is the CLIPPED APPLIED action `a_applied` (`dual_piper_normalised_action`
:138), i.e. what the plant received, WITH the PPO exploration noise still in it. That is
the correct quantity: the question is what the population SAMPLED during training, not
what a deterministic policy would emit at evaluation.

Every scalar here is averaged by rsl_rl over the iteration's 24 steps, so a per-iteration
value is a mean over 24 x 4096 = 98 304 samples. `frac_below_*` is therefore the exact
fraction of (env, step) samples under the threshold, which is what the question asks.
`min_ever_after_50` is a latch, not an average, and is documented as such below.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import ObservationTermCfg

#: D1's measurement: the whole target box is reachable at |a| <= 0.636 (p99 0.595).
#: 0.7 is that bound with headroom, and it is also metric 4's bar, so "interior basin"
#: means the same thing here as it does in the acceptance table.
INTERIOR_THRESHOLD = 0.7

#: Percentiles reported every iteration. The brief asks for the FULL distribution rather
#: than the mean/RMS already reported, because a mean of 0.95 is consistent both with
#: "every env is pinned" and with "most are pinned and a few explore" -- and those are
#: the two different answers this task exists to separate.
PCTS = (0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.00)


class j5_action_probe(ManagerTermBase):
    """Log the `right_joint5` |a| distribution across the env batch. Returns zeros."""

    def __init__(self, cfg: "ObservationTermCfg", env: "ManagerBasedRLEnv"):
        super().__init__(cfg, env)
        term = env.action_manager.get_term(cfg.params.get("action_name", "right_arm_action"))
        names = list(term._joint_names)
        target = cfg.params.get("joint_name", "right_joint5")
        if target not in names:
            raise ValueError(f"{target} not in action term joints {names}")
        # Resolved BY NAME. `find_joints` returns asset order, which is not guaranteed to
        # be joint1..joint6, and a hardcoded column would silently probe the wrong joint.
        self._col = names.index(target)
        self._term = term
        self._min_ever = torch.tensor(float("inf"), device=self.device)
        self._policy_steps = 0

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        return {}

    def __call__(
        self,
        env: "ManagerBasedRLEnv",
        action_name: str = "right_arm_action",
        joint_name: str = "right_joint5",
        latch_after_step: int = 1200,
    ) -> torch.Tensor:
        a = self._term.raw_actions[:, self._col].abs()
        log = env.extras.setdefault("log", {})
        p = "Probe/j5/"

        q = torch.quantile(
            a.float(), torch.tensor(PCTS, device=a.device, dtype=torch.float32)
        )
        for frac, val in zip(PCTS, q):
            log[p + f"p{int(frac * 100):03d}"] = val

        log[p + "mean"] = a.mean()
        log[p + "batch_min"] = a.min()
        # THE HEADLINE. Fraction of (env, step) samples inside the basin D1 proved exists.
        for thr in (0.7, 0.8, 0.9, 0.95):
            log[p + f"frac_below_{int(thr * 100)}"] = (a < thr).float().mean()
        log[p + "n_envs_below_70"] = (a < INTERIOR_THRESHOLD).float().sum()

        # LATCH, not an average: the smallest |a_j5| any env has produced since
        # `latch_after_step` policy steps (iteration 50 x 24 steps = 1200). Monotone
        # non-increasing, so rsl_rl averaging it over 24 steps is harmless -- it is
        # within one step of its true value at every report.
        self._policy_steps += 1
        if self._policy_steps > latch_after_step:
            self._min_ever = torch.minimum(self._min_ever, a.min())
        log[p + "min_ever_after_iter50"] = self._min_ever

        return torch.zeros(env.num_envs, 1, device=self.device)
