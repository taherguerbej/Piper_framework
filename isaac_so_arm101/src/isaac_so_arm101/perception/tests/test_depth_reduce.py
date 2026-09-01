"""The depth-reduction interface: the P2 lesson, pinned so it cannot be undone quietly.

P2 cleanup §3 is the finding these guard: the median-over-a-mask range error is a property of
the TARGET'S SHAPE (implied KAPPA 0.00 for a planar front face, 0.92 for the 25 mm sphere,
2.73 for a cube corner-on), and the shape-independent cure is to SHRINK the neighbourhood,
not to apply a correction constant.
"""

from __future__ import annotations

import ast
import pathlib

import numpy as np
import pytest

from isaac_so_arm101.perception import depth_reduce, labels, synthetic

_REPO = pathlib.Path(__file__).resolve().parents[4]
_SWEEP = _REPO / "scripts" / "analysis" / "p05_resolution_sweep.py"
RADIUS_M = labels.TARGET_RADIUS_M


def _sweep_fn(name: str, ns: dict | None = None):
    """Compile ONE function out of the sweep's source. The module cannot be imported -- it
    launches a `SimulationApp` at import time -- so the duplication in `depth_reduce` is
    checked against the original by behaviour rather than trusted."""
    fn = next(n for n in ast.walk(ast.parse(_SWEEP.read_text()))
              if isinstance(n, ast.FunctionDef) and n.name == name)
    scope = {"np": np, **(ns or {})}
    exec(compile(ast.Module([fn], []), "<sweep>", "exec"), scope)
    return scope[name]


def test_erode4_matches_the_sweep_implementation():
    sweep_erode = _sweep_fn("_erode")
    rng = np.random.default_rng(3)
    for _ in range(50):
        m = rng.random((17, 23)) < rng.uniform(0.1, 0.9)
        assert np.array_equal(depth_reduce.erode4(m), sweep_erode(m))


def test_full_mask_median_reproduces_the_sweep_estimator_on_a_rendered_frame():
    """The negative control must BE P2's estimator, not an approximation of it."""
    sweep_detect = _sweep_fn("detect", {"_erode": _sweep_fn("_erode")})
    K = labels.default_intrinsics()
    for Z in (0.30, 0.50, 0.75):
        r = synthetic.render_sphere_view(synthetic.Sphere(np.array([0.01, -0.02, Z]), RADIUS_M), K)
        ref = sweep_detect(r.rgb, r.depth, False)
        from isaac_so_arm101.perception import baseline_estimate
        det = baseline_estimate.detect_red_blob(r.rgb, r.depth, strict=False)
        assert det.uv == pytest.approx(ref["uv"])
        assert (det.area_px, det.n_valid_px) == (ref["area_px"], ref["n_valid_px"])
        red = depth_reduce.reduce_depth(r.depth, det.mask, det.uv, K,
                                        method=depth_reduce.METHOD_FULL_MASK_MEDIAN)
        assert red.z_m == pytest.approx(ref["depth"])


def test_the_020_fraction_alone_collapses_to_one_pixel_at_the_adopted_resolution():
    """The number this task had to add, demonstrated rather than asserted in prose.

    P2 measured `0.20x` at 518x294 (sphere ~9 px radius). At the ADOPTED resolution the same
    sphere at 0.5 m is a few pixels in radius, so `0.20 * r_mask` is BELOW one pixel and the
    rule degenerates to the centre-pixel ablation. `MIN_CORE_RADIUS_PX` is what stops that.

    REWRITTEN 2026-09-01 for 224x126 / 52.640 deg, AND IT RECORDS A REAL CHANGE. `fx` rose
    53.92 -> 85.51, so the sphere is ~1.6x bigger in pixels and `0.20 * r_mask` grew with it.
    The old test asserted `0.20 * r_mask < 1.0` unconditionally and warned "if this ever
    exceeds 1 px the floor stops being load-bearing". **It now does exceed it, at NEAR.**
    Measured on the rendered sphere at the adopted resolution:

        Z = 0.30 m: r_mask 7.23 px, 0.20*r = 1.445 px  -> the FRACTION wins, floor idle
        Z = 0.50 m: r_mask 4.07 px, 0.20*r = 0.814 px  -> floor raises the radius to 1.0
        Z = 0.75 m: r_mask 2.76 px, 0.20*r = 0.553 px  -> without the floor it collapses to
                                                          the single-nearest-pixel fallback

    So `MIN_CORE_RADIUS_PX` is still load-bearing at nominal and far, and is NOT at near.
    `HANDOFF_STEP8` §2 claimed the floor binds in every candidate x standoff cell; that was
    true at 154x112 and is no longer true at the adopted resolution. Its far-standoff
    argument is unaffected (it turns on 0.75 m, where the floor still binds), but the blanket
    claim is now wrong and this test is the record of it.
    """
    K = labels.default_intrinsics()
    from isaac_so_arm101.perception import baseline_estimate
    for Z, expect_floor_binds in ((0.30, False), (0.50, True), (0.75, True)):
        r = synthetic.render_sphere_view(
            synthetic.Sphere(np.array([0.0, 0.0, Z]), RADIUS_M), K,
            image_size=(labels.IMAGE_HEIGHT, labels.IMAGE_WIDTH))
        det = baseline_estimate.detect_red_blob(r.rgb, r.depth)
        r_mask = depth_reduce.mask_equivalent_radius_px(det.mask)
        binds = bool(0.20 * r_mask < depth_reduce.MIN_CORE_RADIUS_PX)
        assert binds is expect_floor_binds, (
            f"Z={Z}: 0.20*r_mask={0.20 * r_mask:.3f} px vs floor "
            f"{depth_reduce.MIN_CORE_RADIUS_PX} -- the binding regime moved")

    # FAR is the standoff the floor actually rescues: without it, a single pixel.
    r = synthetic.render_sphere_view(
        synthetic.Sphere(np.array([0.0, 0.0, 0.75]), RADIUS_M), K,
        image_size=(labels.IMAGE_HEIGHT, labels.IMAGE_WIDTH))
    det = baseline_estimate.detect_red_blob(r.rgb, r.depth)
    no_floor = depth_reduce.reduce_depth(r.depth, det.mask, det.uv, K, min_core_radius_px=0.0)
    with_floor = depth_reduce.reduce_depth(r.depth, det.mask, det.uv, K)
    assert no_floor.n_px_used == 1, no_floor
    assert with_floor.n_px_used > 1, with_floor


def test_shrinking_the_neighbourhood_reduces_the_range_bias_monotonically():
    """P2 cleanup §3.1's mechanism, re-measured on the rendered sphere at the ADOPTED
    resolution. The direction of the known error is 'larger neighbourhood is worse'."""
    K = labels.default_intrinsics()
    Z = 0.50
    # Deliberately NOT dead-centre: (0,0,Z) projects onto a pixel BOUNDARY (cx = W/2), which
    # is the one sub-pixel phase where the four nearest pixel centres are equidistant.
    centre = np.array([0.008, -0.006, Z])
    r = synthetic.render_sphere_view(synthetic.Sphere(centre, RADIUS_M), K)
    from isaac_so_arm101.perception import baseline_estimate
    det = baseline_estimate.detect_red_blob(r.rgb, r.depth)
    near_true = float(np.linalg.norm(centre)) - RADIUS_M   # near surface along the centre ray

    errs = {}
    for frac in (1.00, 0.75, 0.50, 0.20):
        red = depth_reduce.reduce_depth(r.depth, det.mask, det.uv, K,
                                        core_radius_frac=frac, min_core_radius_px=0.0)
        errs[frac] = abs(red.z_m - _z_of_near_surface(centre, RADIUS_M)) * 1e3
    assert errs[1.00] > errs[0.75] > errs[0.50], errs
    # Below ~0.5x the disk holds only a handful of pixels at 154x112, so the last step is
    # within noise of the one before it rather than a further improvement -- the floor is
    # what keeps it from collapsing to n = 1. What must hold is the ORDER OF MAGNITUDE.
    assert errs[0.20] < errs[1.00] / 4.0, errs


def _z_of_near_surface(centre: np.ndarray, radius: float) -> float:
    """`distance_to_image_plane` of the sphere's near point along the ray through its centre."""
    n = float(np.linalg.norm(centre))
    return float(centre[2] * (1.0 - radius / n))


def test_no_kappa_or_sagitta_correction_anywhere_in_the_reduction_path():
    """Contract §6: KAPPA is a property of the sphere and must not enter the estimator. For a
    planar ArUco it would inject ~4.3 mm where the truth is ~0."""
    for mod in ("depth_reduce.py", "baseline_estimate.py", "labels.py"):
        tree = ast.parse((pathlib.Path(__file__).resolve().parents[1] / mod).read_text())
        # Identifiers only -- prose about why KAPPA is absent is the point of the module and
        # must not trip its own guard.
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        names |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        names |= {a.arg for n in ast.walk(tree) if isinstance(n, ast.arguments) for a in n.args}
        offenders = [x for x in names if "kappa" in x.lower() or "sagitta" in x.lower()]
        assert not offenders, (mod, offenders)


def test_reduce_depth_returns_none_rather_than_zero_when_there_is_no_return():
    """0.0 is a legal depth reading in a clipped range and must never double as 'no return'."""
    K = labels.default_intrinsics()
    depth = np.full((112, 154), np.nan, dtype=np.float32)
    mask = np.zeros((112, 154), dtype=bool)
    mask[50:55, 70:75] = True
    assert depth_reduce.reduce_depth(depth, mask, (72.5, 52.5), K) is None


def test_every_method_reports_its_own_id_and_pixel_count():
    """`method_id` is recorded per frame in any artefact that uses the reduction (§6.1)."""
    K = labels.default_intrinsics()
    r = synthetic.render_sphere_view(synthetic.Sphere(np.array([0.0, 0.0, 0.5]), RADIUS_M), K)
    from isaac_so_arm101.perception import baseline_estimate
    det = baseline_estimate.detect_red_blob(r.rgb, r.depth)
    for m in depth_reduce.METHODS:
        red = depth_reduce.reduce_depth(r.depth, det.mask, det.uv, K, method=m)
        assert red.method_id == m and red.n_px_used >= 1
    with pytest.raises(ValueError):
        depth_reduce.reduce_depth(r.depth, det.mask, det.uv, K, method="whatever")
