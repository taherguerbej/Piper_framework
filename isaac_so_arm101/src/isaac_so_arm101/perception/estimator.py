"""Full perception chain: image + depth + left-arm joints -> target position.

Mirrors the sim estimator's (isaac_so_arm101.training.mdp.dual_piper_teacher_obs
.estimated_target_position) staleness semantics so a policy trained against
the simulated estimate sees the same regimes from the real stack:

  - fresh detection            -> staleness = 0
  - miss, after first detection -> hold the last valid estimate, staleness += 1
  - miss, before first detection -> a configurable prior point, staleness
    pinned at STALENESS_CAP

Deliberately NOT replicated: the sim's 1-step observation delay. That delay
exists only to keep the RL obs manager's read-after-write ordering causal
within a single env.step() — it is a training-loop artifact, not a property
of the perception estimate itself, so a live driver should report its
freshest number immediately.

NO temporal filtering (no EMA/Kalman) — deliberate. The downstream policy
already learned to filter a noisy, occasionally-stale estimate; adding
filtering here would change the noise characteristics it was trained against.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import geometry
from .detector import DEFAULT_DICTIONARY, DetectionResult, detect_marker
from .fk import left_base_to_link6


@dataclass
class Estimate:
    point_base: np.ndarray  # (3,) selected estimate, left-arm base frame
    valid: bool  # True only on a fresh detection this call
    staleness: int  # steps since last fresh detection (capped semantics below)
    route: str  # "depth", "pnp", "hold", or "prior"
    point_base_depth: np.ndarray | None  # route (a): center px + depth backprojection
    point_base_pnp: np.ndarray | None  # route (b): PnP tvec
    disagreement_m: float | None  # ||depth route - pnp route||, when both available


class TargetEstimator:
    STALENESS_CAP = 30

    def __init__(
        self,
        K: np.ndarray,
        dist: np.ndarray,
        marker_size_m: float,
        prior_point_base: tuple[float, float, float] = (0.325, -0.175, 0.35),
        dictionary: int | None = None,
    ):
        self.K = np.asarray(K, dtype=np.float64)
        self.dist = np.asarray(dist, dtype=np.float64) if dist is not None else np.zeros(5)
        self.marker_size_m = marker_size_m
        self.prior_point_base = np.asarray(prior_point_base, dtype=np.float64)
        self.dictionary = dictionary if dictionary is not None else DEFAULT_DICTIONARY
        self.reset()

    def reset(self) -> None:
        self._acquired = False
        self._last_point_base = self.prior_point_base.copy()
        self._staleness = self.STALENESS_CAP

    def update(self, rgb: np.ndarray, depth: np.ndarray, joint_pos: np.ndarray, t: float | None = None) -> Estimate:
        det: DetectionResult | None = detect_marker(
            rgb, self.K, self.dist, self.marker_size_m, dictionary=self.dictionary
        )

        if det is None:
            if self._acquired:
                self._staleness += 1
                point = self._last_point_base
                route = "hold"
            else:
                self._staleness = self.STALENESS_CAP
                point = self.prior_point_base
                route = "prior"
            return Estimate(
                point_base=point,
                valid=False,
                staleness=int(self._staleness),
                route=route,
                point_base_depth=None,
                point_base_pnp=None,
                disagreement_m=None,
            )

        T_base_link6 = left_base_to_link6(joint_pos)
        T_base_optical = T_base_link6 @ geometry.T_link6_optical()

        point_base_pnp = geometry.transform_point(T_base_optical, det.T_cam_marker[:3, 3])

        point_base_depth = None
        u, v = det.center_px
        vi, ui = int(round(v)), int(round(u))
        if 0 <= vi < depth.shape[0] and 0 <= ui < depth.shape[1]:
            z = float(depth[vi, ui])
            if z > 0.0 and np.isfinite(z):
                point_optical_depth = geometry.backproject((u, v), z, self.K)
                point_base_depth = geometry.transform_point(T_base_optical, point_optical_depth)

        disagreement_m = None
        if point_base_depth is not None:
            disagreement_m = float(np.linalg.norm(point_base_depth - point_base_pnp))
            point = point_base_depth
            route = "depth"
        else:
            point = point_base_pnp
            route = "pnp"

        self._acquired = True
        self._last_point_base = point
        self._staleness = 0

        return Estimate(
            point_base=point,
            valid=True,
            staleness=0,
            route=route,
            point_base_depth=point_base_depth,
            point_base_pnp=point_base_pnp,
            disagreement_m=disagreement_m,
        )
