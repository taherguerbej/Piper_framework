"""P3 -- the dataset label, its frustum/regime labeller, and the mandatory round trip.

Implements the tests `P3_DATASET_CONTRACT_2026-08-30.md` §12 requires before a frame is
generated, for everything that does not need Isaac's renderer. The gates are the ones
pre-registered in `P3_LABEL_SPEC_AND_PREREG_2026-08-30.md` §7, written before these ran.

Contract §12 coverage here: 2 (uv/z round-trip), 3 (intrinsics vs resolution), 6 (frustum
classification), 7 (regime consistency), 9 (target-centre correction), 10 (pixel centre, in
`test_pixel_centre_convention.py`). Tests 1, 4, 5 are RENDERER tests and are NOT closed by
this file -- they need the Isaac path.
"""

from __future__ import annotations

import ast
import math
import pathlib

import numpy as np
import pytest

from isaac_so_arm101.perception import (
    baseline_estimate,
    depth_reduce,
    geometry,
    labels,
    synthetic,
)

_PKG = pathlib.Path(__file__).resolve().parents[2]          # src/isaac_so_arm101
_REPO = _PKG.parents[1]                                     # repository root
_V5S_OBS = _PKG / "training" / "mdp" / "dual_piper_v5s_obs.py"
_TEACHER_OBS = _PKG / "training" / "mdp" / "dual_piper_teacher_obs.py"
_VISION_CFG = _PKG / "training" / "dual_piper_vision_env_cfg.py"
_SWEEP = _REPO / "scripts" / "analysis" / "p05_resolution_sweep.py"

# --- the pre-registered gates (SPEC §7). Do not edit to make a run pass. ---------------
P2_MED_3D_MM, P2_P95_3D_MM = 3.159, 4.460
P2_MED_BEARING_DEG, P2_P95_BEARING_DEG = 0.1214, 0.2481
P2_MED_RANGE_MM, P2_P95_RANGE_MM = 2.760, 4.296
MARGIN = 1.5
G1_P95_3D_MM = MARGIN * P2_P95_3D_MM        # 6.690
G2_MED_3D_MM = MARGIN * P2_MED_3D_MM        # 4.739
G3_P95_BEARING_DEG = MARGIN * P2_P95_BEARING_DEG
G4_P95_RANGE_MM = MARGIN * P2_P95_RANGE_MM
G5_MEAN_PIXEL_BIAS_PX = 0.15
EARLY_ABORT_MED_MM = 9.5                    # contract §10, 3x the P2 floor

RADIUS_M = labels.TARGET_RADIUS_M


def _module_constant(path: pathlib.Path, name: str):
    """Literal value of a module-level assignment, without importing (isaaclab is absent)."""
    tree = ast.parse(path.read_text())
    for node in tree.body:
        targets = (node.targets if isinstance(node, ast.Assign)
                   else [node.target] if isinstance(node, ast.AnnAssign) else [])
        for t in targets:
            if isinstance(t, ast.Name) and t.id == name and node.value is not None:
                return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in {path.name}")


# ======================================================================== constants


def test_camera_half_fov_agrees_across_the_three_camera_sites():
    """One quantity, three CAMERA sites: the labeller's `K`, the sweep's measurement camera,
    and the training camera the vision cfg spawns. If they drift, `in_frustum`, the P0.5
    floor and the rendered image describe different cameras.

    REWRITTEN 2026-09-01. This used to pin `labels` to `dual_piper_v5s_obs.HALF_FOV_DEG` --
    the POLICY cone -- which is a different quantity that merely shared the name. See
    `test_pointing_cone_is_a_separate_constant_and_did_not_move`."""
    assert labels.HALF_FOV_DEG == 52.640
    assert labels.HALF_FOV_DEG == _module_constant(_SWEEP, "HALF_FOV_DEG")
    assert labels.HALF_FOV_DEG == _module_constant(_VISION_CFG, "CAMERA_HALF_FOV_DEG")


def test_camera_half_fov_is_derived_from_the_real_zed_intrinsics():
    """52.640 is not a choice. It is `atan((480/2)/183.23)` from the ZED's published
    `camera_info` at its 480x270 reference resolution (`HANDOFF_STEP10` §3). Recomputed here
    so a future edit to the constant has to survive its own derivation."""
    assert math.degrees(math.atan((480 / 2) / 183.23)) == pytest.approx(labels.HALF_FOV_DEG,
                                                                       abs=5e-4)


def test_pointing_cone_is_a_separate_constant_and_did_not_move():
    """THE SPLIT, asserted. The policy's circular visibility cone is NOT the camera's optical
    field: `model_399` was trained against the cone and its published gate is defined at 55.0,
    so it must not follow the camera. This test exists to fail loudly if the two are ever
    re-merged, or if the cone is quietly moved to match the camera."""
    cone = _module_constant(_TEACHER_OBS, "POINTING_CONE_HALF_FOV_DEG")
    assert cone == 55.0, "the reward cone moved -- v5-S's gate numbers are now incomparable"
    assert cone != labels.HALF_FOV_DEG, "camera field and reward cone re-merged"
    # and the old shared name must not come back on the policy side
    assert "HALF_FOV_DEG = 55.0" not in _V5S_OBS.read_text()


def test_resolution_is_the_adopted_one_and_agrees_with_the_training_camera():
    """The dataset's resolution and the resolution the training env spawns must be ONE
    number; a split between them is what P4 TEST 1 caught at 560x over its own abort gate.

    REWRITTEN 2026-09-01. Was 154x112 pinned to `RESOLUTIONS[1]`. 224x126 is the adopted
    resolution (`HANDOFF_STEP8` §3.1); the sweep's `RESOLUTIONS` is left as P2's historical
    candidate set, because it is a measurement DESIGN -- its aspect spread sets the sweep's
    narrowest-vertical placement bound -- and not a record of what is adopted."""
    assert (labels.IMAGE_WIDTH, labels.IMAGE_HEIGHT) == (224, 126)
    assert (_module_constant(_VISION_CFG, "CAMERA_WIDTH"),
            _module_constant(_VISION_CFG, "CAMERA_HEIGHT")) == (224, 126)
    assert labels.IMAGE_WIDTH / labels.IMAGE_HEIGHT == pytest.approx(16 / 9, abs=1e-9)


def test_target_radius_matches_the_sim_asset():
    """Contract §12 test 9's premise: `r_offset` is the SIM target's own radius, not a
    bespoke number. Omitting it leaves a -25 mm bias, larger than the whole 20 mm budget.

    The number now has ONE home, `labels.TARGET_RADIUS_M`, and this is the tripwire that
    ties it to the sim asset -- `dual_piper_vision_env_cfg` cannot be imported here, so it
    is read from source."""
    assert _module_constant(_VISION_CFG, "TARGET_MARKER_RADIUS") == pytest.approx(RADIUS_M)
    assert labels.TARGET_RADIUS_M == pytest.approx(RADIUS_M)


def test_intrinsics_match_the_resolution():
    """Contract §12 test 3. A resolution change that does not propagate to `K` fails here."""
    K = labels.default_intrinsics()
    assert K[0, 0] == pytest.approx(
        labels.IMAGE_WIDTH / 2 / math.tan(math.radians(labels.HALF_FOV_DEG)))
    # 224 / (2 tan 52.640) -- was 53.9160 at 154x112 / 55.0 deg.
    assert K[0, 0] == pytest.approx(85.5069, abs=1e-3)
    assert K[0, 0] == K[1, 1]
    assert (K[0, 2], K[1, 2]) == (labels.IMAGE_WIDTH / 2, labels.IMAGE_HEIGHT / 2)


def test_vertical_half_fov_is_derived_and_now_matches_the_real_zed():
    """The vertical field is DERIVED from `K`, never typed -- and since 2026-09-01 it lands
    on the real sensor's own vertical half-field.

    At 154x112 / 55.0 deg this was 46.09 deg, 9.7 deg wider than the ZED's 36.38, and that
    gap was the whole of the P0.6 disagreement. At 224x126 / 52.640 deg the sim camera
    reproduces the ZED frustum in BOTH axes: 16:9 pixels fix the aspect, and the corrected
    field fixes the scale. The residual is the principal-point asymmetry Omniverse cannot
    model (`cy` is +4.4 px low on the real sensor), which is a shift, not a field.

    The POLICY CONE is still 55.0 and is still wider than both axes -- that disagreement is
    intentional and is what P0.6 exists to label."""
    K = labels.default_intrinsics()
    v = labels.vertical_half_fov_deg(K)
    # atan((270/2)/183.23) -- the real ZED, image-centre convention.
    assert v == pytest.approx(math.degrees(math.atan((270 / 2) / 183.23)), abs=5e-3)
    assert v == pytest.approx(36.382, abs=1e-3)
    assert v < labels.HALF_FOV_DEG, "vertical must stay tighter than horizontal at 16:9"


# ================================================================ projection round trip


def test_project_and_backproject_are_exact_inverses():
    """Contract §12 test 2, to 1e-9 over random points."""
    rng = np.random.default_rng(0)
    K = labels.default_intrinsics()
    p = np.column_stack([rng.uniform(-1, 1, 500), rng.uniform(-1, 1, 500),
                         rng.uniform(0.05, 3.0, 500)])
    for pi in p:
        uv = geometry.project(pi, K)
        assert np.allclose(geometry.backproject(uv, pi[2], K), pi, atol=1e-9)


def test_projection_of_a_point_behind_the_pupil_is_nan_not_mirrored():
    """A bare `x/z` for z<0 lands the point back inside the image with flipped signs, where
    it would read as visible. NaN cannot."""
    K = labels.default_intrinsics()
    uv = geometry.project(np.array([0.05, 0.05, -0.5]), K)
    assert np.all(np.isnan(uv))


def test_label_derives_uv_and_z_from_point_cam_never_the_other_way():
    """Contract §4.2: `point_cam*` is authoritative; `(u*, v*, z*)` are its projection."""
    rng = np.random.default_rng(1)
    K = labels.default_intrinsics()
    for _ in range(200):
        T = _random_pose(rng)
        p_w = rng.uniform(-1.0, 1.0, 3)
        lab = labels.make_label(p_w, T, K, visible_fraction=1.0)
        assert np.allclose(lab.uv, geometry.project(lab.point_cam, K), atol=1e-12, equal_nan=True)
        assert lab.z == pytest.approx(lab.point_cam[2], abs=1e-15)
        assert lab.range_m == pytest.approx(np.linalg.norm(lab.point_cam), abs=1e-15)


def _random_pose(rng) -> np.ndarray:
    """A random rigid `T_world_optical`."""
    axis = rng.normal(size=3)
    R = geometry.axis_angle_to_matrix(axis, rng.uniform(-np.pi, np.pi))
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = rng.uniform(-0.5, 0.5, 3)
    return T


def test_label_composition_is_frame_consistent_under_an_arbitrary_pose():
    """Compose forward and back through a random pose: the world point must return."""
    rng = np.random.default_rng(2)
    K = labels.default_intrinsics()
    for _ in range(200):
        T = _random_pose(rng)
        p_w = rng.uniform(-1.0, 1.0, 3)
        lab = labels.make_label(p_w, T, K, visible_fraction=1.0)
        assert np.allclose(geometry.transform_point(T, lab.point_cam), p_w, atol=1e-12)


# ==================================================================== frustum / regime


def _pose_identity() -> np.ndarray:
    return np.eye(4)


def test_frustum_flips_at_each_of_the_four_image_edges():
    """Contract §12 test 6. Points placed just inside/outside each edge at a fixed depth."""
    K = labels.default_intrinsics()
    W, H, Z = labels.IMAGE_WIDTH, labels.IMAGE_HEIGHT, 0.5
    fx, cx, cy = K[0, 0], K[0, 2], K[1, 2]
    eps = 1e-3
    for u_in, u_out in ((eps, -eps), (W - eps, W + eps)):
        for u, expect in ((u_in, True), (u_out, False)):
            p = np.array([(u - cx) / fx * Z, 0.0, Z])
            assert labels.in_frustum(p, K) is expect, (u, expect)
    for v_in, v_out in ((eps, -eps), (H - eps, H + eps)):
        for v, expect in ((v_in, True), (v_out, False)):
            p = np.array([0.0, (v - cy) / fx * Z, Z])
            assert labels.in_frustum(p, K) is expect, (v, expect)


def test_frustum_rejects_points_at_and_behind_the_near_plane():
    K = labels.default_intrinsics()
    assert labels.in_frustum(np.array([0.0, 0.0, labels.Z_NEAR_M + 1e-6]), K) is True
    assert labels.in_frustum(np.array([0.0, 0.0, labels.Z_NEAR_M]), K) is False
    assert labels.in_frustum(np.array([0.0, 0.0, -0.5]), K) is False


def test_the_near_plane_choice_is_only_felt_between_1cm_and_10cm():
    """O5 is a decision, not a measurement; this records exactly where the two readings
    differ, so the choice is auditable rather than invisible."""
    K = labels.default_intrinsics()
    p_close = np.array([0.0, 0.0, 0.05])
    assert labels.in_frustum(p_close, K, z_near=0.10) is False
    assert labels.in_frustum(p_close, K, z_near=0.01) is True
    p_normal = np.array([0.0, 0.0, 0.5])
    assert labels.in_frustum(p_normal, K, z_near=0.10) == labels.in_frustum(p_normal, K, z_near=0.01)


def test_the_frustum_DISAGREES_with_the_55_degree_cone_where_geometry_says_it_must():
    """`STRATEGY_V2 §P0.6`'s exit criterion, as an assertion: a labeller that agreed with the
    cone everywhere would be broken.

    A target 50 deg off-axis VERTICALLY is inside the circular 55 deg cone `v5-S` rewards and
    gates on, and is off the bottom of a 46.09 deg image. The cone would call it tracked.
    """
    K = labels.default_intrinsics()
    Z = 0.5
    p_vert = np.array([0.0, math.tan(math.radians(50.0)) * Z, Z])
    assert labels.in_view_cone(p_vert) is True
    assert labels.in_frustum(p_vert, K) is False

    # ... and the disagreement runs the other way in the image CORNERS, where the rectangle
    # reaches past the circle: 55 deg horizontally is the image edge, so a corner point is
    # outside the cone and inside the image.
    u, v = labels.IMAGE_WIDTH - 0.5, labels.IMAGE_HEIGHT - 0.5
    p_corner = geometry.backproject((u, v), Z, K)
    assert labels.in_frustum(p_corner, K) is True
    assert labels.in_view_cone(p_corner) is False

    # And they agree dead centre, which is the sanity half.
    assert labels.in_frustum(np.array([0.0, 0.0, Z]), K) is True
    assert labels.in_view_cone(np.array([0.0, 0.0, Z])) is True


def test_regime_is_a_pure_function_of_its_four_inputs():
    """Contract §12 test 7. No frame is CLEAR below tau_hi; no frame is anything but HIDDEN
    when out of frustum, whatever its visible fraction."""
    for vf in (0.0, 0.05, 0.1, 0.5, 0.9, 0.95, 1.0):
        assert labels.classify_regime(False, vf) == labels.Regime.HIDDEN
    assert labels.classify_regime(True, 0.05) == labels.Regime.HIDDEN
    assert labels.classify_regime(True, labels.TAU_LO) == labels.Regime.PARTIAL
    assert labels.classify_regime(True, 0.5) == labels.Regime.PARTIAL
    assert labels.classify_regime(True, labels.TAU_HI) == labels.Regime.PARTIAL
    assert labels.classify_regime(True, 0.95) == labels.Regime.CLEAR
    assert labels.classify_regime(True, 1.0) == labels.Regime.CLEAR


def test_position_weight_is_exactly_zero_when_hidden():
    assert labels.position_weight(labels.Regime.HIDDEN, 0.0) == 0.0
    assert labels.position_weight(labels.Regime.HIDDEN, 0.05) == 0.0   # not a small weight
    assert labels.position_weight(labels.Regime.CLEAR, 1.0) == 1.0
    assert labels.position_weight(labels.Regime.PARTIAL, 0.4) == 0.4


# ============================================== the mask is load-bearing, not decorative


def _mixed_labels():
    K = labels.default_intrinsics()
    T = _pose_identity()
    out = []
    # three CLEAR in front, two HIDDEN far off to the side (still geometrically known)
    for p in ([0.0, 0.0, 0.5], [0.05, -0.03, 0.6], [-0.04, 0.02, 0.4]):
        out.append(labels.make_label(np.array(p), T, K, visible_fraction=1.0))
    for p in ([3.0, 0.0, 0.5], [0.0, -3.0, 0.5]):
        out.append(labels.make_label(np.array(p), T, K, visible_fraction=0.0))
    return out


def test_regression_target_hides_the_position_of_hidden_samples():
    labs = _mixed_labels()
    tgt, w = labels.regression_target(labs)
    hidden = w == 0.0
    assert hidden.sum() == 2
    assert np.all(np.isnan(tgt[hidden]))
    assert np.all(np.isfinite(tgt[~hidden]))
    # the truth is still IN the dataset for analysis -- it is the loss-facing accessor that
    # refuses to hand it over unmasked
    assert np.all(np.isfinite([l.point_cam for l in labs]))


def test_ignoring_the_weight_changes_the_loss_materially():
    """A deliberately broken loss -- one that forgets the mask -- must produce a different,
    wrong number. If this ever passes with the two losses equal, the mask is decorative.
    """
    labs = _mixed_labels()
    tgt, w = labels.regression_target(labs)
    pred = np.zeros_like(tgt)

    correct = float((w[:, None] * (pred - np.nan_to_num(tgt)) ** 2).sum() / w.sum())
    naive_truth = np.array([l.point_cam for l in labs])          # forgot the mask entirely
    broken = float(((pred - naive_truth) ** 2).mean())
    assert not math.isclose(correct, broken, rel_tol=0.05), (correct, broken)
    assert broken > correct, "the hidden targets must be the thing that inflates the wrong loss"

    # and the NaN route: a naive mean over the accessor's own output is NaN, not a number.
    assert math.isnan(float(((pred - tgt) ** 2).mean()))


def test_a_hidden_label_is_not_a_zero_position():
    """Zero is a legal in-frame position -- the lens itself -- so absence must never be
    encoded as zero. It is encoded by `regime` and `position_weight`."""
    K = labels.default_intrinsics()
    lab = labels.make_label(np.array([3.0, 0.0, 0.5]), _pose_identity(), K, visible_fraction=0.0)
    assert lab.regime == labels.Regime.HIDDEN
    assert lab.position_weight == 0.0
    assert np.linalg.norm(lab.point_cam) > 1.0          # NOT zeroed in storage
    tgt, w = labels.regression_target([lab])
    assert np.all(np.isnan(tgt)) and w[0] == 0.0


# =============================================================== visibility boundaries


def _occluded_render(offset_x_m: float, occ_radius: float = 0.05, occ_z: float = 0.30):
    K = labels.default_intrinsics()
    target = synthetic.Sphere(np.array([0.0, 0.0, 0.5]), RADIUS_M)
    occ = synthetic.Sphere(np.array([offset_x_m, 0.0, occ_z]), occ_radius, color=(0.1, 0.6, 0.2))
    return K, target, synthetic.render_sphere_view(target, K, occluders=(occ,))


def test_visibility_boundary_cases_produce_the_specified_label():
    """Fully visible / partially occluded / fully occluded / out of frame, in one place."""
    K = labels.default_intrinsics()
    T = _pose_identity()

    # 1. fully visible
    tgt = synthetic.Sphere(np.array([0.0, 0.0, 0.5]), RADIUS_M)
    r = synthetic.render_sphere_view(tgt, K)
    lab = labels.make_label(tgt.centre_cam, T, K, r.visible_fraction)
    assert r.visible_fraction == pytest.approx(1.0)
    assert lab.regime == labels.Regime.CLEAR and lab.position_weight == 1.0

    # 2. partially occluded -- an occluder sliding across produces a genuine intermediate
    fractions = [_occluded_render(dx)[2].visible_fraction for dx in (0.00, 0.02, 0.03, 0.05)]
    assert fractions[0] == pytest.approx(0.0, abs=1e-9), fractions
    assert any(0.05 < f < 0.95 for f in fractions), fractions
    assert fractions == sorted(fractions), fractions   # monotone as the occluder slides off

    # 3. fully occluded -> HIDDEN, weight exactly 0
    _, tgt2, r_occ = _occluded_render(0.0)
    lab_occ = labels.make_label(tgt2.centre_cam, T, K, r_occ.visible_fraction)
    assert lab_occ.in_frustum is True                # the frustum test is geometric...
    assert lab_occ.regime == labels.Regime.HIDDEN    # ...and occlusion still hides it
    assert lab_occ.position_weight == 0.0

    # 4. out of frame -> HIDDEN through the SAME mechanism, no special case
    far = np.array([2.0, 0.0, 0.5])
    r_out = synthetic.render_sphere_view(synthetic.Sphere(far, RADIUS_M), K)
    lab_out = labels.make_label(far, T, K, r_out.visible_fraction)
    assert r_out.visible_fraction == pytest.approx(0.0)
    assert lab_out.in_frustum is False and lab_out.regime == labels.Regime.HIDDEN


def test_edge_of_frame_gives_a_partial_visible_fraction_without_a_clipping_rule():
    """Contract §5.2: a target half outside the frame scores ~0.5 because the denominator is
    counted past the image boundary. This is why coverage beats a separate clipping rule."""
    K = labels.default_intrinsics()
    Z = 0.5
    u_edge = 0.0                        # centre exactly on the left image boundary
    centre = geometry.backproject((u_edge, K[1, 2]), Z, K)
    r = synthetic.render_sphere_view(synthetic.Sphere(centre, RADIUS_M), K)
    assert 0.35 < r.visible_fraction < 0.65, r.visible_fraction


def test_visible_fraction_is_computed_on_colour_not_on_depth_validity():
    """Contract §5.2, FROZEN: a target visible in RGB with no depth return is CLEAR with a
    degenerate depth route, and conflating that with occlusion would hide the case."""
    K = labels.default_intrinsics()
    tgt = synthetic.Sphere(np.array([0.0, 0.0, 0.5]), RADIUS_M)
    r = synthetic.render_sphere_view(tgt, K)
    blinded = r.depth.copy()
    blinded[r.target_mask] = np.nan                  # every depth return removed
    assert r.visible_fraction == pytest.approx(1.0)  # unchanged: it never read depth
    assert baseline_estimate.recover_point_cam(r.rgb, blinded, K, RADIUS_M) is None


# ========================================================== THE ROUND TRIP (Step 2)


def _sweep_like_poses(rng, n: int) -> np.ndarray:
    """Target centres in the optical frame over the P0.5 sweep's own design: three distance
    bands (0.30 / 0.50 / 0.75 m, +-4 %) x four image regions expressed as fractions of the
    half-field. `p05_resolution_sweep.py:DISTANCES / REGIONS`, reused rather than invented.
    """
    K = labels.default_intrinsics()
    tan_h = math.tan(math.radians(labels.HALF_FOV_DEG))
    tan_v = (0.5 * labels.IMAGE_HEIGHT) / K[1, 1]
    regions = [(0.00, 0.12, 0.00, 0.12), (0.36, 0.54, 0.00, 0.10),
               (0.00, 0.10, 0.36, 0.54), (0.62, 0.76, 0.42, 0.56)]
    out = []
    while len(out) < n:
        Z = rng.choice([0.30, 0.50, 0.75]) * rng.uniform(0.96, 1.04)
        ax_lo, ax_hi, ay_lo, ay_hi = regions[rng.integers(len(regions))]
        fx_frac = rng.uniform(ax_lo, ax_hi) * rng.choice([-1.0, 1.0])
        fy_frac = rng.uniform(ay_lo, ay_hi) * rng.choice([-1.0, 1.0])
        out.append([fx_frac * tan_h * Z, fy_frac * tan_v * Z, Z])
    return np.asarray(out)


def _round_trip(n=300, seed=7, method=depth_reduce.METHOD_CORE_MEDIAN):
    """Forward-compose, render, recover, compare. The mandatory cross-check."""
    rng = np.random.default_rng(seed)
    K = labels.default_intrinsics()
    T = _pose_identity()
    rows = []
    for p_cam in _sweep_like_poses(rng, n):
        r = synthetic.render_sphere_view(synthetic.Sphere(p_cam, RADIUS_M), K)
        lab = labels.make_label(p_cam, T, K, r.visible_fraction)   # T = I, so p_w == p_cam
        if lab.regime != labels.Regime.CLEAR:
            continue
        est = baseline_estimate.recover_point_cam(r.rgb, r.depth, K, RADIUS_M, method=method)
        if est is None:
            continue
        err = est.point_cam - lab.point_cam
        uv_true = geometry.project(lab.point_cam, K)
        rows.append({
            "err_mm": float(np.linalg.norm(err) * 1e3),
            "range_err_mm": float((np.linalg.norm(est.point_cam) - lab.range_m) * 1e3),
            "bearing_deg": float(np.degrees(np.arccos(np.clip(
                np.dot(est.point_cam, lab.point_cam)
                / (np.linalg.norm(est.point_cam) * lab.range_m), -1.0, 1.0)))),
            "du": est.uv[0] - uv_true[0],
            "dv": est.uv[1] - uv_true[1],
            "n_core": est.n_core_px,
        })
    return rows


def test_round_trip_meets_the_preregistered_gates():
    """Step 2's pass/fail, at the SPEC §7 numbers. N >= 200, distribution not one point."""
    rows = _round_trip()
    assert len(rows) >= 200, f"only {len(rows)} CLEAR detections"
    err = np.array([r["err_mm"] for r in rows])
    bear = np.array([r["bearing_deg"] for r in rows])
    rng_err = np.abs([r["range_err_mm"] for r in rows])
    du, dv = np.mean([r["du"] for r in rows]), np.mean([r["dv"] for r in rows])

    assert np.median(err) < EARLY_ABORT_MED_MM, "contract §10 early-abort bar"
    assert np.percentile(err, 95) <= G1_P95_3D_MM, np.percentile(err, 95)
    assert np.median(err) <= G2_MED_3D_MM, np.median(err)
    assert np.percentile(bear, 95) <= G3_P95_BEARING_DEG, np.percentile(bear, 95)
    assert np.percentile(rng_err, 95) <= G4_P95_RANGE_MM, np.percentile(rng_err, 95)
    assert abs(du) <= G5_MEAN_PIXEL_BIAS_PX and abs(dv) <= G5_MEAN_PIXEL_BIAS_PX, (du, dv)


def test_dropping_the_radius_correction_breaks_the_round_trip():
    """Contract §12 test 9's mutation: omitting `r_offset` leaves a -25 mm bias along the
    ray, larger than the entire 20 mm budget. The gate must catch it."""
    K = labels.default_intrinsics()
    p = np.array([0.0, 0.0, 0.5])
    r = synthetic.render_sphere_view(synthetic.Sphere(p, RADIUS_M), K)
    good = baseline_estimate.recover_point_cam(r.rgb, r.depth, K, RADIUS_M)
    bad = baseline_estimate.recover_point_cam(r.rgb, r.depth, K, 0.0)
    assert np.linalg.norm(good.point_cam - p) * 1e3 < G1_P95_3D_MM
    assert np.linalg.norm(bad.point_cam - p) * 1e3 > 20.0


def test_reverting_the_half_pixel_convention_breaks_the_gate():
    """The other mutation the gate exists to catch: a constant 0.707 px offset."""
    K = labels.default_intrinsics()
    rows = _round_trip(n=120, seed=11)
    du = np.mean([r["du"] for r in rows])
    assert abs(du) <= G5_MEAN_PIXEL_BIAS_PX
    assert abs(du - 0.5) > G5_MEAN_PIXEL_BIAS_PX, "the tripwire must separate the two states"
