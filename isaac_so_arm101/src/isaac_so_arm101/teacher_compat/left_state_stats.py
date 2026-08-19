"""Read-only left-arm joint-state statistics for the P0.2 mechanism follow-up.

Answers one descriptive question: **do the left-arm state distributions actually separate
condition A (native v3) from condition C (external scripted sweep), and does either sit
against its joint limits?**

Definitions, fixed here so the numbers cannot be read two ways:

- **hard limits** ``lo_h, hi_h`` — Isaac Lab's ``joint_pos_limits`` (from the USD/URDF).
- **soft envelope** ``lo_s, hi_s`` — Isaac Lab's ``soft_joint_pos_limits``, which is
  ALREADY the 0.9-scaled band ``mean +/- 0.5 * range * soft_joint_pos_limit_factor``
  (``articulation.py:1657-1664``, factor 0.9 at ``robots/dual_piper/dual_piper.py:97``).
  "Inside the 0.9 envelope" therefore means inside ``soft_joint_pos_limits``; it is not a
  second scaling applied on top.
- **normalised position** ``(q - lo_h) / (hi_h - lo_h)`` in [0, 1] — 0.5 is mid-range.
- **normalised distance to the nearer hard limit** ``min(q - lo_h, hi_h - q) / (hi_h - lo_h)``
  — 0 means pinned against a hard stop, 0.5 means mid-range.
- **excursion** ``max(0, lo_s - q, q - hi_s)`` in radians — how far outside the 0.9 envelope
  the joint actually is, 0 when inside.

This module only observes; nothing here feeds an observation, an action or a reward.

torch-only by design — see the note at the bottom of ``contract.py``.
"""

from __future__ import annotations

import torch

__all__ = ["LeftStateStats"]


class LeftStateStats:
    """Streaming per-joint statistics over masked (valid) environments and steps."""

    def __init__(self, hard_limits: torch.Tensor, soft_limits: torch.Tensor, *, n_bins: int = 20):
        """``hard_limits`` / ``soft_limits``: (N_envs, N_joints, 2) lower/upper."""
        if hard_limits.shape != soft_limits.shape or hard_limits.shape[-1] != 2:
            raise ValueError("limits must both be (N_envs, N_joints, 2)")
        self.lo_h, self.hi_h = hard_limits[..., 0], hard_limits[..., 1]
        self.lo_s, self.hi_s = soft_limits[..., 0], soft_limits[..., 1]
        self.range_h = (self.hi_h - self.lo_h).clamp(min=1e-9)
        self.n_joints = hard_limits.shape[1]
        self.n_bins = int(n_bins)
        dev = hard_limits.device
        z = lambda: torch.zeros(self.n_joints, device=dev, dtype=torch.float64)
        self._dmin_sum, self._npos_sum = z(), z()
        self._dmin_min = torch.full((self.n_joints,), float("inf"), device=dev, dtype=torch.float64)
        self._dmin_max = torch.full((self.n_joints,), -float("inf"), device=dev, dtype=torch.float64)
        self._q_min = torch.full((self.n_joints,), float("inf"), device=dev, dtype=torch.float64)
        self._q_max = torch.full((self.n_joints,), -float("inf"), device=dev, dtype=torch.float64)
        self._exc_max, self._inside, self._count = z(), z(), z()
        self._hist = torch.zeros(self.n_joints, self.n_bins, device=dev, dtype=torch.float64)

    def update(self, q: torch.Tensor, valid: torch.Tensor) -> None:
        """Accumulate one step. ``q``: (N_envs, N_joints); ``valid``: (N_envs,) bool."""
        if not valid.any():
            return
        q = q[valid].double()
        lo_h, hi_h = self.lo_h[valid].double(), self.hi_h[valid].double()
        lo_s, hi_s = self.lo_s[valid].double(), self.hi_s[valid].double()
        rng = self.range_h[valid].double()

        npos = (q - lo_h) / rng
        dmin = torch.minimum(q - lo_h, hi_h - q) / rng
        inside = (q >= lo_s) & (q <= hi_s)
        exc = torch.maximum(torch.zeros_like(q), torch.maximum(lo_s - q, q - hi_s))

        self._dmin_sum += dmin.sum(dim=0)
        self._npos_sum += npos.sum(dim=0)
        self._dmin_min = torch.minimum(self._dmin_min, dmin.amin(dim=0))
        self._dmin_max = torch.maximum(self._dmin_max, dmin.amax(dim=0))
        self._q_min = torch.minimum(self._q_min, q.amin(dim=0))
        self._q_max = torch.maximum(self._q_max, q.amax(dim=0))
        self._exc_max = torch.maximum(self._exc_max, exc.amax(dim=0))
        self._inside += inside.double().sum(dim=0)
        self._count += float(q.shape[0])

        idx = (npos.clamp(0.0, 1.0 - 1e-9) * self.n_bins).long()
        for j in range(self.n_joints):
            self._hist[j] += torch.bincount(idx[:, j], minlength=self.n_bins).double()

    def summary(self) -> list[dict[str, float]]:
        """Per-joint aggregate rows. ``frac_outside_soft`` is 1 - ``frac_inside_soft``."""
        n = self._count.clamp(min=1)
        out = []
        for j in range(self.n_joints):
            hist = self._hist[j]
            out.append({
                "joint": j,
                "n_samples": float(self._count[j]),
                "mean_norm_pos": float(self._npos_sum[j] / n[j]),
                "mean_dist_to_limit_norm": float(self._dmin_sum[j] / n[j]),
                "min_dist_to_limit_norm": float(self._dmin_min[j]),
                "max_dist_to_limit_norm": float(self._dmin_max[j]),
                "frac_inside_soft_envelope": float(self._inside[j] / n[j]),
                "frac_outside_soft_envelope": float(1.0 - self._inside[j] / n[j]),
                "max_excursion_beyond_soft_rad": float(self._exc_max[j]),
                "q_min_rad": float(self._q_min[j]),
                "q_max_rad": float(self._q_max[j]),
                "hist": (hist / hist.sum().clamp(min=1)).tolist(),
            })
        return out

    @staticmethod
    def histogram_overlap(hist_a: list[float], hist_b: list[float]) -> float:
        """Overlap coefficient of two normalised histograms: 1.0 identical, 0.0 disjoint.

        This is the descriptive answer to "do the distributions separate?" — it makes no
        causal claim, and a low value means only that the two conditions visit different
        parts of the joint's range.
        """
        return float(sum(min(a, b) for a, b in zip(hist_a, hist_b)))
