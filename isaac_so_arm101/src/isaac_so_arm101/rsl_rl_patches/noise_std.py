"""Per-dimension action-noise instrumentation for rsl_rl, plus an opt-in std ceiling.

WHY THIS EXISTS — a standing defect in the rsl_rl + IsaacLab + clipped-action template,
not in any one task (`HANDOFF_stage3i_v5s_collapse_2026-08-29.md`, §3):

    On any action dimension whose mean saturates the action clip, the sampled noise
    cannot change the outcome -- `ppo.py` scores the RAW Gaussian sample while the
    IsaacLab vecenv wrapper `torch.clamp`s before `env.step`. The advantage is then
    independent of that action, the policy-gradient term for its sigma is zero in
    expectation, and the entropy bonus is the only one-signed force left. Sigma grows
    LINEARLY and without bound. Adam normalises by gradient RMS, so a small
    `entropy_coef` (0.005 here) is NOT protective and there is no equilibrium.

Measured in two independent runs -- `dual_piper_search_v5s` (`left_joint2`, 0.50 -> 1.50)
and `dual_piper_reach_v5r_j5clip` (`j5`, 0.25 -> 1.82). It is **invisible in
`Policy/mean_noise_std`**, which moved only 0.195 -> 0.357 while one dimension tripled.

Two changes, both applied at import time:

1. **`Policy/noise_std_dim{i}`** -- the per-DIMENSION noise std, logged every iteration
    by appending to `OnPolicyRunner.log`. Always on. Additive: it writes TensorBoard
    scalars and touches no tensor that training reads, so a run's weights, RNG stream and
    checkpoints are unchanged by it.
2. **`RSL_RL_STD_CEILING_AFTER`** -- the iteration the clamp arms at, default 0.
    **A ceiling below `init_noise_std` binds at iteration 0 on EVERY dimension**, which is
    a global cut to early exploration, not an anti-runaway measure: with ceiling 0.5 and
    the standard `init_noise_std = 1.0`, a from-scratch v5-S run logged all six dims at
    ~0.494 on iteration 0 and diverged from its seed-matched baseline immediately
    (Stage 3l). Stage 3j did not see this because it RESUMED from `model_399`, whose stds
    were already `[0.081, 0.501, 0.129, 0.178, 0.195, 0.098]` -- only d1 was near the
    ceiling, which is what made it surgical there. **On a from-scratch run set a warmup**
    past the initial decay (v5-S: d1 is 0.35 by iteration 100, turns upward around 350, so
    200 is a safe arming point) and the clamp then binds only on the dimension that climbs
    back.
3. **An end-of-training report** -- when `OnPolicyRunner.learn` returns, the per-dimension
    history collected above is checked for the runaway signature and printed. Warning only:
    it cannot raise, cannot change a run and cannot fail one. See
    :mod:`~isaac_so_arm101.rsl_rl_patches.noise_check` for the statistic and the threshold.
4. **`RSL_RL_STD_CEILING`** -- an opt-in hard ceiling on the noise std, clamping the
    PARAMETER in place (not merely the sampled value) at the top of
    `ActorCritic.update_distribution`, so the runaway cannot accumulate. **Unset -- the
    default -- is bit-identical upstream behaviour.** Stage 3j held `d1` flat at
    0.494-0.500 for 1101 iterations with `RSL_RL_STD_CEILING=0.5` while the other five
    dimensions were untouched.

WIRING. Importing this module is enough; that is the mechanism
`tasks/reach/agents/rgbd_actor_critic.py` already uses to change rsl_rl from inside this
repo. `training/agents/rsl_rl_ppo_cfg.py` imports it, so every dual-Piper task registered
through `training/` carries it. Another agent-cfg module opts in with one line:

    from isaac_so_arm101.rsl_rl_patches import noise_std  # noqa: F401

HISTORY. Stage 3j ran these as edits to `.venv/.../rsl_rl/`, which die with a venv
rebuild. Stage 3k moved them here and restored site-packages to pristine; this module is
now the only copy. `tools/v5s_collapse/rsl_rl_3j.patch` is kept as the record of what
Stage 3j actually ran and must NOT be reapplied.

LIMITS, stated:

* The ceiling patches `ActorCritic` only. `ActorCriticRecurrent`, `StudentTeacher` and
  `StudentTeacherRecurrent` define their own `update_distribution` and are NOT covered;
  neither is this repo's `RGBDActorCritic`, which is not an `ActorCritic` subclass. The
  logging covers any policy exposing a `std` or `log_std` parameter and silently skips
  one that exposes neither.
* The clamp runs per forward pass, so a logged value can sit ~1.2e-03 above the ceiling
  between the last optimiser step and the next forward (measured max 0.50120 at ceiling
  0.50). That is not a leak.
* `RSL_RL_STD_CEILING` is read once, at import. Set it in the environment before
  launching, as Stage 3j did.

A ceiling treats the symptom. The targeted fix is to penalise the RAW pre-clip action
(`action_l2` is post-clamp and therefore blind exactly where the blindness matters);
Stage 3i §6 ranks the candidates. Do NOT reach for a tighter action clip: it makes the
runaway faster, not slower (§3.3, dose-response).
"""

from __future__ import annotations

import functools
import math
import os

import torch

from rsl_rl.modules import ActorCritic
from rsl_rl.runners import on_policy_runner as _runner_mod

#: Attribute stamped on a wrapped function so `install()` is idempotent.
_MARK = "_isaac_so_arm101_noise_std_patched"
#: Attribute on the runner holding `(iteration, std vector)` for the end-of-run report.
_HISTORY = "_isaac_so_arm101_std_history"


def _read_ceiling() -> float | None:
    """`RSL_RL_STD_CEILING` as a float; None when unset or empty (=> upstream behaviour)."""
    raw = os.environ.get("RSL_RL_STD_CEILING")
    return float(raw) if raw else None


_STD_CEILING = _read_ceiling()
#: Iteration at which the ceiling arms (`RSL_RL_STD_CEILING_AFTER`, default 0 = at once).
_STD_CEILING_AFTER = int(os.environ.get("RSL_RL_STD_CEILING_AFTER") or 0)
#: Latest iteration seen by the logger; the clamp has no other clock.
_ITER = 0


def noise_std_parameter(policy) -> torch.Tensor | None:
    """The noise-std PARAMETER per action dimension, or None if the policy has none.

    Deliberately the parameter and not `policy.action_std` (the distribution's stddev):
    the parameter is what the entropy bonus drives and what a checkpoint carries in
    `model_state_dict['std']`, and it is defined before any forward pass.
    """
    std = getattr(policy, "std", None)
    if std is not None:
        return std.detach().abs().flatten()
    log_std = getattr(policy, "log_std", None)
    if log_std is not None:
        return torch.exp(log_std.detach()).flatten()
    return None


def log_per_dim_noise_std(runner, it: int) -> int:
    """Write `Policy/noise_std_dim{i}` for every action dimension. Returns how many."""
    writer = getattr(runner, "writer", None)
    if writer is None:
        return 0
    std = noise_std_parameter(runner.alg.policy)
    if std is None:
        return 0
    global _ITER
    _ITER = it
    values = std.tolist()
    for i, v in enumerate(values):
        writer.add_scalar(f"Policy/noise_std_dim{i}", v, it)
    # keep the same values for the end-of-run check; a few floats per iteration
    if getattr(runner, _HISTORY, None) is None:
        setattr(runner, _HISTORY, [])
    getattr(runner, _HISTORY).append((it, values))
    return len(values)


def clamp_noise_std(policy) -> bool:
    """Project the noise-std parameter back under the ceiling. No-op when unset."""
    if _STD_CEILING is None or _ITER < _STD_CEILING_AFTER:
        return False
    with torch.no_grad():
        if policy.noise_std_type == "scalar":
            policy.std.data.clamp_(max=_STD_CEILING)
        else:
            policy.log_std.data.clamp_(max=math.log(_STD_CEILING))
    return True


def _wrap_log(original):
    @functools.wraps(original)
    def log(self, locs: dict, width: int = 80, pad: int = 35):
        result = original(self, locs, width=width, pad=pad)
        log_per_dim_noise_std(self, locs["it"])
        return result

    setattr(log, _MARK, True)
    return log


def _wrap_update_distribution(original):
    @functools.wraps(original)
    def update_distribution(self, obs):
        clamp_noise_std(self)
        return original(self, obs)

    setattr(update_distribution, _MARK, True)
    return update_distribution


def report_after_training(runner) -> str | None:
    """Format the end-of-run runaway report, or None if there is no history."""
    from . import noise_check  # local: keeps `python -m ...noise_check` a clean entry point

    history = getattr(runner, _HISTORY, None)
    if not history:
        return None
    label = getattr(runner, "log_dir", "") or ""
    return noise_check.format_report(noise_check.analyse(history), label=label)


def _wrap_learn(original):
    @functools.wraps(original)
    def learn(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        # Warning only. A defect in the check must never damage a finished run, so
        # everything here is inside the guard, including the printing.
        try:
            text = report_after_training(self)
            if text:
                print("\n" + text, flush=True)
        except Exception as exc:  # noqa: BLE001 - deliberately swallowing everything
            print(f"[noise-std check] skipped: {type(exc).__name__}: {exc}", flush=True)
        return result

    setattr(learn, _MARK, True)
    return learn


def install() -> bool:
    """Apply both patches. Idempotent; returns True only if this call changed something."""
    applied = False
    if not getattr(_runner_mod.OnPolicyRunner.log, _MARK, False):
        _runner_mod.OnPolicyRunner.log = _wrap_log(_runner_mod.OnPolicyRunner.log)
        applied = True
    if not getattr(_runner_mod.OnPolicyRunner.learn, _MARK, False):
        _runner_mod.OnPolicyRunner.learn = _wrap_learn(_runner_mod.OnPolicyRunner.learn)
        applied = True
    if not getattr(ActorCritic.update_distribution, _MARK, False):
        ActorCritic.update_distribution = _wrap_update_distribution(ActorCritic.update_distribution)
        applied = True
    if applied and _STD_CEILING is not None:
        # An opt-in that changes training must announce itself; a run whose log does not
        # say this was NOT ceilinged, whatever the launching shell believed.
        print(
            f"[noise-std] RSL_RL_STD_CEILING = {_STD_CEILING}"
            f" (armed from iteration {_STD_CEILING_AFTER})",
            flush=True,
        )
    return applied


install()
