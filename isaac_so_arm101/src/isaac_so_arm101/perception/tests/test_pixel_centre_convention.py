"""The pixel-centre convention, pinned so the P0.5 half-pixel defect cannot come back.

`np.nonzero` gives integer pixel INDICES. A projection using `cx = W/2` places the
optical axis on a pixel BOUNDARY, i.e. pixel `i` spans [i, i+1) and its centre is
`i + 0.5`. A centroid built from raw indices is therefore half a pixel low on both axes.

Found 2026-08-30: it was the dominant term in the P0.5 bearing error, constant at
|(du, dv)| ~ 0.5*sqrt(2) = 0.707 px across all six resolutions.
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

_ANALYSIS = Path(__file__).resolve().parents[4] / "scripts" / "analysis"
SWEEP = _ANALYSIS / "p05_resolution_sweep.py"
TARGET_POSE = _ANALYSIS / "target_pose_from_camera.py"
STATIC_DEPTH = _ANALYSIS / "static_depth_test.py"

# `sim_camera_verification.py` deliberately does NOT carry the correction: its centroid is
# over CHANGED pixels in a render diff and is never compared against a projected truth, so
# a constant offset shared by both frames cancels. Left alone on purpose
# (HANDOFF_P2_cleanup_2026-08-30.md §2, site C) -- and deliberately not pinned by a test,
# which would only obstruct a later decision to change it.


def _fn_source(path: Path, name: str) -> str:
    fn = next(n for n in ast.walk(ast.parse(path.read_text()))
              if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.unparse(fn)


def _synthetic_disk(w, h, cu, cv, radius):
    """Binary disk whose true centre is (cu, cv) in PIXEL-CENTRE coordinates."""
    vs, us = np.mgrid[0:h, 0:w]
    return ((us + 0.5 - cu) ** 2 + (vs + 0.5 - cv) ** 2) <= radius ** 2


def test_index_mean_is_half_a_pixel_low_and_the_plus_half_fixes_it():
    """The defect and its fix, demonstrated on a disk with an exactly known centre."""
    w, h, cu, cv, r = 64, 64, 32.0, 32.0, 9.0
    m = _synthetic_disk(w, h, cu, cv, r)
    vs, us = np.nonzero(m)
    raw = (us.mean(), vs.mean())
    fixed = (us.mean() + 0.5, vs.mean() + 0.5)
    assert np.allclose(raw, (cu - 0.5, cv - 0.5), atol=1e-9), raw
    assert np.allclose(fixed, (cu, cv), atol=1e-9), fixed


def test_offset_is_exactly_half_a_pixel_regardless_of_disk_size():
    """It is a convention offset, not a quantisation effect: it does NOT shrink with N."""
    for radius in (2.0, 4.0, 9.0, 20.0, 30.0):
        m = _synthetic_disk(128, 128, 64.0, 64.0, radius)
        vs, us = np.nonzero(m)
        assert np.isclose(64.0 - us.mean(), 0.5, atol=1e-9)
        assert np.isclose(64.0 - vs.mean(), 0.5, atol=1e-9)


def test_sweep_detector_applies_the_plus_half():
    """The P0.5 harness must carry the correction -- parsed, no isaaclab import."""
    src = _fn_source(SWEEP, "detect")
    assert "us.mean()) + 0.5" in src and "vs.mean()) + 0.5" in src, (
        "p05_resolution_sweep.detect() must convert index-mean to pixel-centre "
        "coordinates by adding 0.5 to both axes")


def test_target_pose_from_camera_applies_the_plus_half():
    """Site A (HANDOFF_P2_cleanup_2026-08-30.md §2). Standalone diagnostic, but it is the
    natural hand-eye check tool and the defect is 3.16 mm at 0.5 m on its 320x240 camera."""
    src = _fn_source(TARGET_POSE, "detect_targets")
    assert "us.mean()) + 0.5" in src and "vs.mean()) + 0.5" in src, (
        "target_pose_from_camera.detect_targets() must add 0.5 to both axes")


def test_static_depth_test_applies_the_plus_half_in_BOTH_branches():
    """Site B. `sphere_masks` has two centroid paths and BOTH are index-based: the
    `cv2 is None` fallback via np.nonzero, and cv2.connectedComponentsWithStats, whose
    centroids are bit-identical to the nonzero index mean (see the test below)."""
    src = _fn_source(STATIC_DEPTH, "sphere_masks")
    assert "xs.mean()) + 0.5" in src and "ys.mean()) + 0.5" in src, (
        "static_depth_test.sphere_masks() cv2-None fallback must add 0.5 to both axes")
    assert "cent[i][0]) + 0.5" in src and "cent[i][1]) + 0.5" in src, (
        "static_depth_test.sphere_masks() cv2 path must add 0.5 to both axes")


def test_cv2_connected_component_centroids_are_index_based_like_nonzero():
    """WHY the cv2 branch needs the same fix -- measured, not assumed."""
    cv2 = pytest.importorskip("cv2")
    w = h = 64
    cu = cv_ = 32.0
    m = _synthetic_disk(w, h, cu, cv_, 9.0).astype(np.uint8)
    n, _lab, stats, cent = cv2.connectedComponentsWithStats(m, connectivity=8)
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    vs, us = np.nonzero(m)
    assert np.allclose([cent[i][0], cent[i][1]], [us.mean(), vs.mean()], atol=1e-9)
    assert np.allclose([cent[i][0] + 0.5, cent[i][1] + 0.5], [cu, cv_], atol=1e-9)


# --------------------------------------------------------------------------------------
# P3 (2026-08-30): the dataset labeller is the fifth site and gets the same treatment.
# Contract test 10 -- "reverting to index-mean puts a constant 0.707 px = ~6.6 mm bias at
# 0.5 m into every label".
# --------------------------------------------------------------------------------------

BASELINE_EST = Path(__file__).resolve().parents[1] / "baseline_estimate.py"


def test_baseline_estimate_detector_applies_the_plus_half():
    """Site D -- the label generator's recovery path."""
    src = _fn_source(BASELINE_EST, "detect_red_blob")
    assert "us.mean()) + 0.5" in src and "vs.mean()) + 0.5" in src, (
        "baseline_estimate.detect_red_blob() must convert index-mean to pixel-centre "
        "coordinates by adding 0.5 to both axes")


def test_label_projection_round_trips_a_disk_centroid_to_its_own_centre():
    """The behavioural half of site D: a synthetic sphere rendered dead-centre must have its
    detected centroid land on `(cx, cy)` exactly, and `project()` must agree.

    This is the test that would have caught the defect without anyone knowing to look for it:
    it compares the DETECTED centroid against the PROJECTED truth, in one place.
    """
    from isaac_so_arm101.perception import baseline_estimate, geometry, labels, synthetic

    K = labels.default_intrinsics()
    centre = np.array([0.0, 0.0, 0.5])
    render = synthetic.render_sphere_view(synthetic.Sphere(centre, 0.025), K)
    det = baseline_estimate.detect_red_blob(render.rgb, render.depth)
    uv_true = geometry.project(centre, K)
    assert np.allclose(uv_true, [K[0, 2], K[1, 2]], atol=1e-12)
    assert np.allclose(det.uv, uv_true, atol=1e-9), (det.uv, uv_true)
    # And the defect, injected: dropping the +0.5 moves it exactly half a pixel on both axes.
    vs, us = np.nonzero(det.mask)
    assert np.allclose((us.mean(), vs.mean()), (uv_true[0] - 0.5, uv_true[1] - 0.5), atol=1e-9)


def test_depth_reduce_core_disk_is_measured_in_pixel_centre_coordinates():
    """The reduction neighbourhood is a disk around `uv`; if it were built from raw indices
    it would sit half a pixel up-left of the centroid and bias the tap on both axes."""
    from isaac_so_arm101.perception import depth_reduce

    src = _fn_source(depth_reduce.__file__ and Path(depth_reduce.__file__), "reduce_depth")
    assert "xx + 0.5 - u" in src and "yy + 0.5 - v" in src, (
        "depth_reduce.reduce_depth() must measure the core neighbourhood from pixel CENTRES")
