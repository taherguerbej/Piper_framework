"""Correlated (bursty) detection dropout for the simulated perception model.

Authoritative reference: ``TEACHER_STUDENT_STRATEGY_V2.md`` §7.2, correction 2.

WHY THIS EXISTS — **FACT**: the estimator's existing ``extra_dropout_prob``
(``training/mdp/dual_piper_teacher_obs.py:232-234``) is an i.i.d. per-step coin flip.
Its dwell time in the "not detected" state is therefore one step in expectation, so
``stale_frac`` saturates at exactly the dropout probability and ``staleness`` never
climbs past one or two. The whole 24-cell noise-envelope sweep consequently says
NOTHING about sustained staleness — yet real search produces 60+ consecutive stale
steps, and the frozen teacher's behaviour in that regime is the thing P0.2 needs to
know about.

This is a two-state Markov chain per environment:

    VISIBLE  --p_hide-->  OCCLUDED        p_hide = 1 / mean_visible_steps
    OCCLUDED --p_show-->  VISIBLE         p_show = 1 / mean_occluded_steps

Dwell times are geometric with the requested means, so an occlusion lasts tens of
steps rather than one. It composes with (does not replace) the geometric FOV test and
the i.i.d. dropout: a detection survives only if all of them pass.

The chain draws from its OWN generator rather than the global torch RNG. That is
deliberate: the P0.2 harness pairs runs by seed to compare observations step by step
against condition A, and a model that consumed draws from the shared stream would
shift every subsequent sim draw and destroy the pairing.

torch-only by design — see the note at the bottom of ``contract.py``.
"""

from __future__ import annotations

import torch

__all__ = ["BurstDropout"]


class BurstDropout:
    """Per-env two-state visibility chain. ``step()`` returns a "suppressed" mask."""

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        *,
        mean_visible_steps: float,
        mean_occluded_steps: float,
        seed: int = 0,
    ):
        if mean_visible_steps <= 0.0 or mean_occluded_steps <= 0.0:
            raise ValueError("mean dwell times must be positive (in policy steps)")
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.mean_visible_steps = float(mean_visible_steps)
        self.mean_occluded_steps = float(mean_occluded_steps)
        self.p_hide = min(1.0, 1.0 / self.mean_visible_steps)
        self.p_show = min(1.0, 1.0 / self.mean_occluded_steps)
        self._gen = torch.Generator(device=self.device)
        self._gen.manual_seed(int(seed))
        #: True = currently occluded (detection suppressed).
        self.occluded = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    @property
    def stationary_occluded_fraction(self) -> float:
        """Long-run fraction of steps spent occluded — the sanity check on the params."""
        return self.mean_occluded_steps / (self.mean_visible_steps + self.mean_occluded_steps)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """Restart the chain in the VISIBLE state for ``env_ids``.

        Starting visible rather than in the stationary distribution keeps the start of
        an episode comparable across conditions: any early staleness then comes from
        the geometry (the target genuinely outside the cone), not from a coin flip
        taken before the episode began.
        """
        idx = slice(None) if env_ids is None else env_ids
        self.occluded[idx] = False

    def step(self) -> torch.Tensor:
        """Advance one policy step; returns the (N,) bool mask of suppressed detections."""
        roll = torch.rand(self.num_envs, generator=self._gen, device=self.device)
        hide = (~self.occluded) & (roll < self.p_hide)
        show = self.occluded & (roll < self.p_show)
        self.occluded = (self.occluded | hide) & ~show
        return self.occluded
