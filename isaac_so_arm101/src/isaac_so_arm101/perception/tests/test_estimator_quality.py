"""The cross-route quality signal: it reports, it never rejects.

`Perception_Framework_Design.md:44-45` specifies the check — "Disagreement > 1 cm => depth
bias or intrinsics issue" — and `estimator.py:108` had been computing the number and
throwing it away. These tests pin down both halves of the intended behaviour: that the
verdict is right, and that NOTHING downstream of it moved.

The second half is the one that matters. v3 trained with `extra_dropout_prob` unset (0.0),
so every miss it ever saw was FOV-geometric; the noise-envelope sweep measured tolerance
for 10% dropout and nothing above it. A signal that quietly dropped frames would put the
deployed estimator outside the envelope the policy was validated in.
"""

from __future__ import annotations

import inspect

import numpy as np

from isaac_so_arm101.perception import estimator as estimator_mod
from isaac_so_arm101.perception import fk
from isaac_so_arm101.perception.detector import DetectionResult
from isaac_so_arm101.perception.estimator import (
    QUALITY_OK,
    QUALITY_SUSPECT,
    QUALITY_UNCHECKED,
    ROUTE_DISAGREEMENT_MAX_M,
    TargetEstimator,
)
from isaac_so_arm101.perception.synthetic import render_marker_view, sample_camera_marker_pose

K = np.array([[2200.0, 0.0, 960.0], [0.0, 2200.0, 540.0], [0.0, 0.0, 1.0]])
IMAGE_SIZE = (1080, 1920)
MARKER_SIZE_M = 0.09


def _frame(seed: int = 0):
    rng = np.random.default_rng(seed)
    T_cam_marker = sample_camera_marker_pose(rng, MARKER_SIZE_M, K, IMAGE_SIZE)
    rgb, depth = render_marker_view(T_cam_marker, K, MARKER_SIZE_M, IMAGE_SIZE)
    lower, upper = fk.joint_limits()
    return rgb, depth, rng.uniform(lower, upper)


def _new() -> TargetEstimator:
    return TargetEstimator(K=K, dist=np.zeros(5), marker_size_m=MARKER_SIZE_M)


def _centroid_px(rgb, depth):
    """The pixel the estimator will sample depth at, so a test can perturb exactly it."""
    from isaac_so_arm101.perception.detector import detect_marker

    det = detect_marker(rgb, K, np.zeros(5), MARKER_SIZE_M)
    assert det is not None
    u, v = det.center_px
    return int(round(v)), int(round(u))


# ---------------------------------------------------------------------------
# The four states
# ---------------------------------------------------------------------------


def test_good_disagreement_is_reported_ok():
    rgb, depth, q = _frame()
    est = _new()
    e = est.update(rgb, depth, q)

    assert e.valid and e.route == "depth"
    assert e.disagreement_m is not None
    assert e.disagreement_m <= ROUTE_DISAGREEMENT_MAX_M, (
        f"synthetic routes should agree well inside the threshold, got {e.disagreement_m:.4f} m"
    )
    assert e.quality == QUALITY_OK
    assert est.quality_counts == {QUALITY_OK: 1, QUALITY_SUSPECT: 0, QUALITY_UNCHECKED: 0}


def test_suspect_disagreement_is_flagged_but_not_rejected():
    """The core A2 guarantee: a bad frame is FLAGGED, and otherwise treated exactly as before.

    5 cm of injected depth bias at the sampled pixel — the same shape of fault the check
    exists to catch (a depth bias or a focal-scale error moves one route and not the other).
    """
    rgb, depth, q = _frame(seed=1)
    vi, ui = _centroid_px(rgb, depth)
    corrupted = depth.copy()
    corrupted[vi, ui] += 0.05

    est = _new()
    e = est.update(rgb, corrupted, q)

    assert e.quality == QUALITY_SUSPECT
    assert e.disagreement_m > ROUTE_DISAGREEMENT_MAX_M
    # ... and nothing else changed: still valid, still fresh, still the depth route, and the
    # returned point is still the depth point. Not dropped, not silently swapped to PnP.
    assert e.valid is True
    assert e.staleness == 0
    assert e.route == "depth"
    assert np.array_equal(e.point_base, e.point_base_depth)
    assert est.quality_counts[QUALITY_SUSPECT] == 1


def test_invalid_depth_is_unchecked_not_suspect():
    """No depth at the centroid => PnP-only => no cross-check exists. Absence is not failure."""
    rgb, depth, q = _frame(seed=2)
    vi, ui = _centroid_px(rgb, depth)

    for bad in (0.0, -1.0, np.nan, np.inf):
        blanked = depth.copy()
        blanked[vi, ui] = bad
        est = _new()
        e = est.update(rgb, blanked, q)
        assert e.route == "pnp", f"depth={bad} should fall back to PnP"
        assert e.point_base_depth is None
        assert e.disagreement_m is None
        assert e.quality == QUALITY_UNCHECKED
        assert e.valid is True and e.staleness == 0  # fallback semantics preserved
        assert est.quality_counts[QUALITY_UNCHECKED] == 1


def test_invalid_pnp_no_detection_holds_and_keeps_the_held_quality():
    """A failed detection is the 'invalid PnP' path: solvePnP never runs, so we hold."""
    rgb, depth, q = _frame(seed=3)
    blank = np.full((IMAGE_SIZE[0], IMAGE_SIZE[1], 3), 200, dtype=np.uint8)
    est = _new()

    fresh = est.update(rgb, depth, q)
    assert fresh.quality == QUALITY_OK

    held = est.update(blank, depth, q)
    assert held.valid is False and held.route == "hold" and held.staleness == 1
    assert held.disagreement_m is None
    # The held POINT is the ok measurement, so the held quality is 'ok' too. Resetting it
    # to 'unchecked' would discard what is known about the number being reported.
    assert held.quality == QUALITY_OK
    assert np.array_equal(held.point_base, fresh.point_base)


def test_invalid_pnp_non_finite_pose_is_suspect_not_ok(monkeypatch):
    """A NaN from PnP must not be classified 'ok'.

    `nan > threshold` is False, so a naive comparison would rate the worst possible frame
    as agreeing. This is the branch that catches it.
    """
    rgb, depth, q = _frame(seed=4)
    from isaac_so_arm101.perception.detector import detect_marker as real_detect

    def nan_pnp(rgb_, K_, dist_, size_, dictionary=None):
        det = real_detect(rgb_, K_, dist_, size_)
        assert det is not None
        T = det.T_cam_marker.copy()
        T[:3, 3] = np.nan
        return DetectionResult(det.marker_id, det.corners_px, det.center_px, T,
                               det.reprojection_error_px)

    monkeypatch.setattr(estimator_mod, "detect_marker", nan_pnp)
    est = _new()
    e = est.update(rgb, depth, q)

    assert e.disagreement_m is not None and not np.isfinite(e.disagreement_m)
    assert e.quality == QUALITY_SUSPECT
    assert e.valid is True and e.route == "depth"  # fallback semantics still preserved


def test_prior_before_first_detection_is_unchecked():
    blank = np.full((IMAGE_SIZE[0], IMAGE_SIZE[1], 3), 200, dtype=np.uint8)
    est = _new()
    e = est.update(blank, np.zeros(IMAGE_SIZE, dtype=np.float32), np.zeros(6))
    assert e.route == "prior" and e.valid is False
    assert e.quality == QUALITY_UNCHECKED
    assert e.staleness == TargetEstimator.STALENESS_CAP


# ---------------------------------------------------------------------------
# Nothing else moved
# ---------------------------------------------------------------------------


def test_quality_defaults_to_unchecked_on_the_dataclass():
    """Existing constructions of Estimate that predate A2 stay valid, defaulting to unchecked."""
    from isaac_so_arm101.perception.estimator import Estimate

    e = Estimate(point_base=np.zeros(3), valid=False, staleness=0, route="prior",
                 point_base_depth=None, point_base_pnp=None, disagreement_m=None)
    assert e.quality == QUALITY_UNCHECKED


def test_threshold_is_the_contract_number_and_not_a_constructor_knob():
    assert ROUTE_DISAGREEMENT_MAX_M == 0.01  # Perception_Framework_Design.md:44-45
    params = set(inspect.signature(TargetEstimator.__init__).parameters)
    assert not any("disagree" in p or "threshold" in p or "quality" in p for p in params), (
        f"the threshold must not be tunable per-estimator; found {sorted(params)}"
    )


def test_counts_accumulate_and_survive_reset():
    """The counters describe the SESSION — they are what would size any future gate."""
    rgb, depth, q = _frame(seed=6)
    vi, ui = _centroid_px(rgb, depth)
    corrupted = depth.copy()
    corrupted[vi, ui] += 0.05

    est = _new()
    est.update(rgb, depth, q)
    est.update(rgb, corrupted, q)
    est.reset()
    est.update(rgb, depth, q)

    assert est.quality_counts[QUALITY_OK] == 2
    assert est.quality_counts[QUALITY_SUSPECT] == 1
    assert sum(est.quality_counts.values()) == 3


def test_quality_never_changes_route_or_validity():
    """Sweep injected depth bias across the threshold; only `quality` may respond."""
    rgb, depth, q = _frame(seed=8)
    vi, ui = _centroid_px(rgb, depth)

    seen = set()
    for bias in (0.0, 0.002, 0.02, 0.5):
        d = depth.copy()
        d[vi, ui] += bias
        e = _new().update(rgb, d, q)
        assert e.valid is True
        assert e.route == "depth"
        assert e.staleness == 0
        assert np.array_equal(e.point_base, e.point_base_depth)
        seen.add(e.quality)
    assert seen == {QUALITY_OK, QUALITY_SUSPECT}, f"expected both verdicts across the sweep, got {seen}"
