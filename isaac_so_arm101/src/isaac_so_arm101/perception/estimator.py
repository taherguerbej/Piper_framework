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

CALIBRATION: this estimator is the ONE consumer that should use a MEASURED
`left_link6 -> camera` transform (and a measured focal correction) once hand-eye
has been run — pass a `RuntimeCalibration`. It defaults to nominal, so an
estimator constructed the old way behaves exactly as before.

The policy's `left_camera_frame_pose` observation must NOT follow: it has to keep
reporting the frame the policy trained against. See runtime_calibration.py's
module docstring for why that split exists and how it is enforced.

QUALITY SIGNAL: the two 3D routes (depth back-projection and ArUco PnP) take
their scale from physically different sources, so their difference is an
independent check on the estimate. `Perception_Framework_Design.md` specifies it:
"Disagreement > 1 cm => depth bias or intrinsics issue". Every Estimate now
carries `quality`, and the estimator counts the outcomes in `quality_counts`.

It REPORTS, it does not reject. A suspect frame is still returned, still
`valid=True`, still routed exactly as before — because dropping frames would
introduce a non-geometric dropout mode the policy never trained against (v3 ran
with `extra_dropout_prob` unset, i.e. 0.0; the noise-envelope sweep measured
tolerance for 10% dropout and nothing above it). Turning this signal into a gate
is a separate decision that needs that budget in hand, which is what
`quality_counts` is for.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import geometry
from .detector import DEFAULT_DICTIONARY, DetectionResult, detect_marker
from .fk import left_base_to_link6
from .runtime_calibration import RuntimeCalibration


# Cross-route agreement threshold, from Perception_Framework_Design.md:44-45
# ("Disagreement > 1 cm => depth bias or intrinsics issue"). Deliberately a module
# constant and NOT a constructor or CLI parameter: it is the contract's number, and a
# threshold that can be widened from the command line on a disappointing day is not a
# check. If real data exceeds it, that is a finding to chase, not a value to retune.
ROUTE_DISAGREEMENT_MAX_M = 0.01

# `Estimate.quality` values.
QUALITY_OK = "ok"                # both routes available and agreed within the threshold
QUALITY_SUSPECT = "suspect"      # both routes available and did NOT agree (or a route
                                 # returned a non-finite point) — the estimate is still
                                 # returned, flagged
QUALITY_UNCHECKED = "unchecked"  # no cross-check was possible: depth invalid at the
                                 # centroid (PnP-only), or no fresh detection at all


@dataclass
class Estimate:
    point_base: np.ndarray  # (3,) selected estimate, left-arm base frame
    valid: bool  # True only on a fresh detection this call
    staleness: int  # steps since last fresh detection (capped semantics below)
    route: str  # "depth", "pnp", "hold", or "prior"
    point_base_depth: np.ndarray | None  # route (a): center px + depth backprojection
    point_base_pnp: np.ndarray | None  # route (b): PnP tvec
    disagreement_m: float | None  # ||depth route - pnp route||, when both available
    # Cross-route verdict for the point being returned. On a hold this carries forward the
    # quality of the estimate being held — the point IS that measurement, so resetting it
    # to "unchecked" would launder a suspect reading into an unqualified one.
    quality: str = QUALITY_UNCHECKED


# The pre-acquisition output, in the LEFT ARM'S BASE frame. Module-level because the
# deploy-side target source has to report the same point before its first detection, and
# a second hand-written copy of it there would be a silent divergence.
DEFAULT_PRIOR_POINT_BASE = (0.325, -0.175, 0.35)


class TargetEstimator:
    STALENESS_CAP = 30

    def __init__(
        self,
        K: np.ndarray,
        dist: np.ndarray,
        marker_size_m: float,
        prior_point_base: tuple[float, float, float] = DEFAULT_PRIOR_POINT_BASE,
        dictionary: int | None = None,
        calibration: RuntimeCalibration | None = None,
    ):
        # Resolved ONCE, here, rather than per-frame: an estimator's geometry must not be
        # able to change under it mid-run, and `K_published` keeps the uncorrected value
        # visible so a log can show what the camera actually reported vs what was used.
        self.calibration = calibration if calibration is not None else RuntimeCalibration.nominal()
        # .copy(): np.asarray returns a VIEW of an array that is already float64, so
        # without it a caller mutating K afterwards would retroactively change this
        # record of what the camera actually reported. self.K is already a copy
        # (resolve_K copies), so only this one needed it.
        self.K_published = np.array(K, dtype=np.float64, copy=True)
        self.K = self.calibration.resolve_K(self.K_published)
        self.T_link6_cam = self.calibration.resolve_T_link6_cam()
        self.dist = np.asarray(dist, dtype=np.float64) if dist is not None else np.zeros(5)
        self.marker_size_m = marker_size_m
        self.prior_point_base = np.asarray(prior_point_base, dtype=np.float64)
        self.dictionary = dictionary if dictionary is not None else DEFAULT_DICTIONARY
        # Deliberately NOT cleared by reset(): the question these answer — "what fraction of
        # this session's frames were suspect?" — is what sizes any future decision to gate
        # on the signal, and it is a property of the rig and the run, not of an episode.
        self.quality_counts = {QUALITY_OK: 0, QUALITY_SUSPECT: 0, QUALITY_UNCHECKED: 0}
        self.reset()

    def reset(self) -> None:
        self._acquired = False
        self._last_point_base = self.prior_point_base.copy()
        self._last_quality = QUALITY_UNCHECKED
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
                quality = self._last_quality
            else:
                self._staleness = self.STALENESS_CAP
                point = self.prior_point_base
                route = "prior"
                quality = QUALITY_UNCHECKED  # the prior is not a measurement
            self.quality_counts[quality] += 1
            return Estimate(
                point_base=point,
                valid=False,
                staleness=int(self._staleness),
                route=route,
                point_base_depth=None,
                point_base_pnp=None,
                disagreement_m=None,
                quality=quality,
            )

        T_base_link6 = left_base_to_link6(joint_pos)
        # self.T_link6_cam, NOT geometry.T_link6_optical(): this is the deployment chain and
        # it follows the measured mount. The policy's camera-pose OBSERVATION deliberately
        # does not — see the module docstring.
        T_base_optical = T_base_link6 @ self.T_link6_cam

        point_base_pnp = geometry.transform_point(T_base_optical, det.T_cam_marker[:3, 3])

        point_base_depth = None
        u, v = det.center_px
        vi, ui = int(round(v)), int(round(u))
        if 0 <= vi < depth.shape[0] and 0 <= ui < depth.shape[1]:
            z = float(depth[vi, ui])
            if z > 0.0 and np.isfinite(z):
                point_optical_depth = geometry.backproject((u, v), z, self.K)
                point_base_depth = geometry.transform_point(T_base_optical, point_optical_depth)

        # Route selection is UNCHANGED by the quality signal: depth still wins when it is
        # available, PnP is still the fallback. The verdict is reported alongside, never
        # used to pick a route or drop a frame.
        disagreement_m = None
        if point_base_depth is not None:
            disagreement_m = float(np.linalg.norm(point_base_depth - point_base_pnp))
            point = point_base_depth
            route = "depth"
        else:
            point = point_base_pnp
            route = "pnp"

        if disagreement_m is None:
            quality = QUALITY_UNCHECKED  # PnP-only: nothing to cross-check against
        elif not np.isfinite(disagreement_m):
            # A non-finite distance means one of the routes produced a non-finite point.
            # Checked explicitly because `nan > threshold` is False, which would otherwise
            # classify the worst possible frame as "ok".
            quality = QUALITY_SUSPECT
        elif disagreement_m > ROUTE_DISAGREEMENT_MAX_M:
            quality = QUALITY_SUSPECT
        else:
            quality = QUALITY_OK
        self.quality_counts[quality] += 1

        self._acquired = True
        self._last_point_base = point
        self._last_quality = quality
        self._staleness = 0

        return Estimate(
            point_base=point,
            valid=True,
            staleness=0,
            route=route,
            point_base_depth=point_base_depth,
            point_base_pnp=point_base_pnp,
            disagreement_m=disagreement_m,
            quality=quality,
        )
