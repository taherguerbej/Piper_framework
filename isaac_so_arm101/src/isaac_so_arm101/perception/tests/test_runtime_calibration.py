"""The measured-calibration override, and the rule it exists to enforce.

The rule: a measured `left_link6 -> camera` transform belongs to the ESTIMATOR's
deployment chain and must never reach the policy's camera-pose OBSERVATION, which has to
keep reporting the frame v3 trained against.

The tests that matter most here are not the ones checking the override works — they are
`test_nominal_*`, which check that nothing else moved while it was working. A future
refactor that "simplifies" the override into module state inside `geometry` would pass a
naive round-trip test and fail those.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pytest

from isaac_so_arm101.perception import fk, geometry
from isaac_so_arm101.perception.detector import detect_marker
from isaac_so_arm101.perception.estimator import TargetEstimator
from isaac_so_arm101.perception.runtime_calibration import (
    RuntimeCalibration,
    focal_scale_from_measurement,
    load_handeye_npz,
)
from isaac_so_arm101.perception.synthetic import render_marker_view, sample_camera_marker_pose

K = np.array([[2200.0, 0.0, 960.0], [0.0, 2200.0, 540.0], [0.0, 0.0, 1.0]])
IMAGE_SIZE = (1080, 1920)
MARKER_SIZE_M = 0.09

# A deliberately WRONG-looking measured mount: 12 mm and ~4 deg off nominal. Large enough
# that any test confusing it with nominal fails unambiguously, small enough to stay a
# plausible hand-eye outcome rather than a degenerate matrix.
MEASURED_T = geometry.pose_to_matrix(
    (-0.08374 + 0.012, 0.00111 - 0.004, 0.035 + 0.003),
    geometry.matrix_to_quat_wxyz(
        geometry.axis_angle_to_matrix(np.array([0.0, 1.0, 0.0]), np.radians(4.0))
        @ geometry.quat_wxyz_to_matrix((0.92388, 0.0, 0.0, -0.38268))
    ),
)


def _one_detection(seed: int = 0):
    """A single synthetic marker view plus a joint config, shared by several tests."""
    rng = np.random.default_rng(seed)
    T_cam_marker = sample_camera_marker_pose(rng, MARKER_SIZE_M, K, IMAGE_SIZE)
    rgb, depth = render_marker_view(T_cam_marker, K, MARKER_SIZE_M, IMAGE_SIZE)
    lower, upper = fk.joint_limits()
    joint_pos = rng.uniform(lower, upper)
    return rgb, depth, joint_pos, T_cam_marker


# ---------------------------------------------------------------------------
# The override does what it says
# ---------------------------------------------------------------------------


def test_default_estimator_is_bit_identical_to_nominal():
    """No calibration passed => the pre-existing behaviour, exactly. Regression guard."""
    est = TargetEstimator(K=K, dist=np.zeros(5), marker_size_m=MARKER_SIZE_M)
    assert np.array_equal(est.T_link6_cam, geometry.T_link6_optical())
    assert np.array_equal(est.K, np.asarray(K, dtype=np.float64))
    assert np.array_equal(est.K_published, est.K)
    assert est.calibration.is_nominal


def test_calibrated_estimator_uses_the_measured_transform():
    rgb, depth, joint_pos, _ = _one_detection()
    calib = RuntimeCalibration(T_link6_cam=MEASURED_T, source="unit-test")

    est_nom = TargetEstimator(K=K, dist=np.zeros(5), marker_size_m=MARKER_SIZE_M)
    est_cal = TargetEstimator(K=K, dist=np.zeros(5), marker_size_m=MARKER_SIZE_M, calibration=calib)

    e_nom = est_nom.update(rgb, depth, joint_pos)
    e_cal = est_cal.update(rgb, depth, joint_pos)
    assert e_nom.valid and e_cal.valid

    # The two must differ, and by exactly what the two transforms predict — not merely
    # "differ", which a silently broken chain would also satisfy.
    T_base_link6 = fk.left_base_to_link6(joint_pos)
    p_optical = geometry.invert_transform(T_base_link6 @ geometry.T_link6_optical())
    p_opt = geometry.transform_point(p_optical, e_nom.point_base)
    expected = geometry.transform_point(T_base_link6 @ MEASURED_T, p_opt)
    assert np.allclose(e_cal.point_base, expected, atol=1e-9)
    assert np.linalg.norm(e_cal.point_base - e_nom.point_base) > 1e-3


def test_focal_scale_applies_to_fx_fy_only():
    calib = RuntimeCalibration(focal_scale=1.058)
    K_out = calib.resolve_K(K)
    assert K_out[0, 0] == pytest.approx(K[0, 0] * 1.058)
    assert K_out[1, 1] == pytest.approx(K[1, 1] * 1.058)
    assert K_out[0, 2] == K[0, 2]  # a focal error does not move the principal point
    assert K_out[1, 2] == K[1, 2]
    assert np.array_equal(K, np.array([[2200.0, 0.0, 960.0], [0.0, 2200.0, 540.0], [0.0, 0.0, 1.0]]))


def test_focal_scale_reaches_both_3d_routes():
    """Both the PnP route and the depth back-projection must see the corrected K.

    Applying it to only one is the specific way this override could look like it works
    while making the two routes disagree by construction — and route disagreement is the
    signal we intend to use as a bias alarm, so corrupting it would be self-defeating.
    """
    rgb, depth, joint_pos, _ = _one_detection(seed=3)
    calib = RuntimeCalibration(focal_scale=1.058, source="unit-test")
    est = TargetEstimator(K=K, dist=np.zeros(5), marker_size_m=MARKER_SIZE_M, calibration=calib)

    e = est.update(rgb, depth, joint_pos)
    assert e.valid and e.point_base_depth is not None and e.point_base_pnp is not None

    det_scaled = detect_marker(rgb, calib.resolve_K(K), np.zeros(5), MARKER_SIZE_M)
    det_raw = detect_marker(rgb, K, np.zeros(5), MARKER_SIZE_M)
    assert det_scaled is not None and det_raw is not None
    # PnP moved with the scale ...
    assert not np.allclose(det_scaled.T_cam_marker[:3, 3], det_raw.T_cam_marker[:3, 3], atol=1e-6)
    # ... and the estimator's PnP route matches the SCALED solve, not the published one.
    T_base_optical = fk.left_base_to_link6(joint_pos) @ geometry.T_link6_optical()
    expected_pnp = geometry.transform_point(T_base_optical, det_scaled.T_cam_marker[:3, 3])
    assert np.allclose(e.point_base_pnp, expected_pnp, atol=1e-9)

    # The depth route's lateral components are computed from fx/fy, so they moved too.
    est_nom = TargetEstimator(K=K, dist=np.zeros(5), marker_size_m=MARKER_SIZE_M)
    e_nom = est_nom.update(rgb, depth, joint_pos)
    assert not np.allclose(e.point_base_depth, e_nom.point_base_depth, atol=1e-6)


# ---------------------------------------------------------------------------
# The rule: nothing else moves
# ---------------------------------------------------------------------------


def test_nominal_observation_path_is_unaffected_by_a_live_calibration():
    """The policy's camera-pose observation must be byte-identical with a calibration live.

    This recomputes the expression `dual_policy_deploy.py::DualPolicyObsBuilder
    ._left_camera_pose_world` uses — `left_base_to_link6(q) @ geometry.T_link6_optical()`
    — rather than importing it: that module lives in the sibling oscbf checkout and pulls
    in jax/cbfpy/pybullet, which do not belong in this suite. `test_deploy_obs_builder_
    still_reads_the_nominal_constant` is the canary for the real file.
    """
    _, _, joint_pos, _ = _one_detection(seed=7)
    T_base_link6 = fk.left_base_to_link6(joint_pos)
    obs_pose_before = T_base_link6 @ geometry.T_link6_optical()

    calib = RuntimeCalibration(T_link6_cam=MEASURED_T, focal_scale=1.058, source="unit-test")
    est = TargetEstimator(K=K, dist=np.zeros(5), marker_size_m=MARKER_SIZE_M, calibration=calib)
    assert not np.array_equal(est.T_link6_cam, geometry.T_link6_optical())  # override IS live

    obs_pose_after = fk.left_base_to_link6(joint_pos) @ geometry.T_link6_optical()
    assert np.array_equal(obs_pose_before, obs_pose_after)


def test_nominal_constants_are_untouched_by_loading_a_calibration(tmp_path):
    """No global state: the constants and the accessor must be identical afterwards."""
    pos_before = geometry.LEFT_LINK6_TO_OPTICAL_POS
    quat_before = geometry.LEFT_LINK6_TO_OPTICAL_QUAT_WXYZ
    T_before = geometry.T_link6_optical().copy()

    npz = _write_solved_npz(tmp_path / "handeye.npz", MEASURED_T, usable=True)
    calib = load_handeye_npz(npz)
    TargetEstimator(K=K, dist=np.zeros(5), marker_size_m=MARKER_SIZE_M, calibration=calib)

    assert geometry.LEFT_LINK6_TO_OPTICAL_POS == pos_before
    assert geometry.LEFT_LINK6_TO_OPTICAL_QUAT_WXYZ == quat_before
    assert np.array_equal(geometry.T_link6_optical(), T_before)


def test_calibration_does_not_alias_the_caller_s_array():
    T = MEASURED_T.copy()
    calib = RuntimeCalibration(T_link6_cam=T)
    T[0, 3] = 999.0
    assert calib.T_link6_cam[0, 3] != 999.0


def test_deploy_obs_builder_still_reads_the_nominal_constant():
    """Canary on the sibling oscbf checkout: the obs builder must not follow the override.

    A text check, deliberately: importing that module needs jax/cbfpy/pybullet from another
    venv. It fires if someone rewires `_left_camera_pose_world` onto an estimator's
    calibrated transform, which is the one edit that would silently break v3's
    reproducibility. Skipped when the sibling checkout is not present.
    """
    deploy = Path("/mnt/data/oscbf-piper-fork/oscbf/dual_arm/dual_policy_deploy.py")
    if not deploy.exists():
        pytest.skip(f"sibling oscbf checkout not present at {deploy}")
    text = deploy.read_text()
    start = text.index("def _left_camera_pose_world")
    # Bound the window at the next method rather than a fixed character count, or the
    # check silently starts reading _right_ee_world and can fail for the wrong reason.
    nxt = text.find("\n    def ", start)
    body = text[start:nxt if nxt != -1 else len(text)]
    assert "_geometry.T_link6_optical()" in body, (
        "dual_policy_deploy._left_camera_pose_world no longer reads the nominal constant. "
        "The policy's camera-pose observation must keep matching what v3 trained against; "
        "only the ESTIMATOR follows a measured calibration."
    )
    assert "T_link6_cam" not in body, (
        "dual_policy_deploy._left_camera_pose_world appears to use a measured T_link6_cam. "
        "That is the observation path — it must stay nominal."
    )


# ---------------------------------------------------------------------------
# The loader refuses what should not be deployed
# ---------------------------------------------------------------------------


def _write_solved_npz(path: Path, T: np.ndarray, usable: bool, note: str = "unit-test"):
    """Write a file through the REAL writer, so the loader is tested against it.

    `collect_handeye.py` is a script rather than a package module, hence the path insert.
    Building the fixture by hand instead would let the writer and reader drift apart
    silently, which is exactly the class of bug this file is meant to catch.
    """
    scripts_hw = Path(__file__).resolve().parents[4] / "scripts" / "hw"
    if str(scripts_hw) not in sys.path:
        sys.path.insert(0, str(scripts_hw))
    import collect_handeye as ch

    n = 4
    result = {
        "per_method": {m: T for m in ch.DEFAULT_METHODS},
        "T_link6_cam": T,
        "chosen_method": ch.CHOSEN_METHOD,
        "usable": usable,
        "usable_note": note,
        "pairwise_max_rotation_deg": 0.0,
        "pairwise_max_translation_mm": 0.0,
        "nearer_preflip": [],
        "prior_note": "unit-test",
        "quality": {"ok": True, "n_poses": n, "max_pairwise_rotation_deg": 90.0,
                    "axis_diversity": 0.3, "translation_spread_m": 0.2},
        "report": "=== hand-eye solve (unit-test) ===",
    }
    ch.save_session(
        path,
        [np.eye(4)] * n, [np.eye(4)] * n, [np.full(6, 0.1 * i) for i in range(1, n + 1)],
        result=result,
        capture=ch._capture_provenance(0.10, 1.0, "unit-test"),
    )
    return path


def _save_capture_only(path: Path):
    """A capture with no solve in it, written by the real writer."""
    scripts_hw = Path(__file__).resolve().parents[4] / "scripts" / "hw"
    if str(scripts_hw) not in sys.path:
        sys.path.insert(0, str(scripts_hw))
    import collect_handeye as ch

    ch.save_session(path, [np.eye(4)] * 4, [np.eye(4)] * 4,
                    [np.full(6, 0.1 * i) for i in range(1, 5)])
    return path


def test_loader_roundtrips_a_real_solve(tmp_path):
    npz = _write_solved_npz(tmp_path / "handeye.npz", MEASURED_T, usable=True)
    calib = load_handeye_npz(npz)
    assert np.allclose(calib.T_link6_cam, MEASURED_T, atol=1e-12)
    assert calib.focal_scale == 1.0
    assert not calib.is_nominal
    assert calib.provenance["chosen_method"] == "park"
    assert "MEASURED" in calib.describe()


def test_loader_refuses_an_unusable_solve(tmp_path):
    npz = _write_solved_npz(tmp_path / "bad.npz", MEASURED_T, usable=False,
                            note="methods disagree by 172 deg")
    with pytest.raises(ValueError, match="usable=False"):
        load_handeye_npz(npz)
    # ... but an explicit inspection override still works, and says so in the note.
    calib = load_handeye_npz(npz, require_usable=False)
    assert calib.note.startswith("REJECTED SOLVE")


def test_loader_refuses_a_capture_only_file(tmp_path):
    scripts_hw = Path(__file__).resolve().parents[4] / "scripts" / "hw"
    if str(scripts_hw) not in sys.path:
        sys.path.insert(0, str(scripts_hw))
    import collect_handeye as ch

    path = tmp_path / "capture_only.npz"
    ch.save_session(path, [np.eye(4)] * 4, [np.eye(4)] * 4,
                    [np.full(6, 0.1 * i) for i in range(1, 5)])
    with pytest.raises(ValueError, match="capture, not a result"):
        load_handeye_npz(path)


def test_loader_refuses_a_solve_with_no_verdict(tmp_path):
    path = tmp_path / "no_verdict.npz"
    with open(path, "wb") as handle:
        np.savez(handle, T_link6_cam=MEASURED_T, has_solve=np.array(True))
    with pytest.raises(ValueError, match="no `usable` verdict"):
        load_handeye_npz(path)


def test_loader_refuses_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_handeye_npz(tmp_path / "nope.npz")


# ---------------------------------------------------------------------------
# focal_scale_from_measurement
# ---------------------------------------------------------------------------


def test_focal_scale_from_the_recorded_rig_measurement():
    """The 2026-07-09 numbers: implied 193.8 vs published 183.23."""
    assert focal_scale_from_measurement(193.8, 183.23) == pytest.approx(1.0577, abs=1e-4)


def test_focal_scale_refuses_implausible_pairs():
    with pytest.raises(ValueError, match="not a focal-scale error"):
        focal_scale_from_measurement(733.0, 183.23)  # 1920-wide fx vs a 480-wide K
    with pytest.raises(ValueError):
        focal_scale_from_measurement(-1.0, 183.23)
    with pytest.raises(ValueError):
        focal_scale_from_measurement(np.nan, 183.23)


def test_runtime_calibration_rejects_malformed_inputs():
    with pytest.raises(ValueError, match="4x4"):
        RuntimeCalibration(T_link6_cam=np.eye(3))
    with pytest.raises(ValueError, match="non-finite"):
        RuntimeCalibration(T_link6_cam=np.full((4, 4), np.nan))
    with pytest.raises(ValueError, match="focal_scale"):
        RuntimeCalibration(focal_scale=0.0)


# ---------------------------------------------------------------------------
# Verification checkpoint additions
# ---------------------------------------------------------------------------


def test_no_calibration_and_explicit_nominal_are_indistinguishable():
    """Every field of every Estimate, over hits AND misses — not just the internals.

    `test_default_estimator_is_bit_identical_to_nominal` checks the resolved attributes;
    this checks the actual output, including the hold/prior regimes where a mistake would
    show up as wrong staleness rather than a wrong point.
    """
    a = TargetEstimator(K=K, dist=np.zeros(5), marker_size_m=MARKER_SIZE_M)
    b = TargetEstimator(K=K, dist=np.zeros(5), marker_size_m=MARKER_SIZE_M,
                        calibration=RuntimeCalibration.nominal())
    blank = np.full((IMAGE_SIZE[0], IMAGE_SIZE[1], 3), 200, dtype=np.uint8)
    zeros = np.zeros(IMAGE_SIZE, dtype=np.float32)

    for i in range(8):
        if i % 3 == 2:  # forced miss -> exercises prior/hold/staleness
            rgb, depth, q = blank, zeros, np.zeros(6)
        else:
            rgb, depth, q, _ = _one_detection(seed=i)
        ea, eb = a.update(rgb, depth, q), b.update(rgb, depth, q)
        assert ea.route == eb.route and ea.valid == eb.valid and ea.staleness == eb.staleness
        assert np.array_equal(ea.point_base, eb.point_base)
        for field in ("point_base_depth", "point_base_pnp"):
            va, vb = getattr(ea, field), getattr(eb, field)
            assert (va is None) == (vb is None)
            if va is not None:
                assert np.array_equal(va, vb)
        assert ea.disagreement_m == eb.disagreement_m


def test_focal_scale_is_not_a_whole_matrix_multiply():
    """K_used is NOT `focal_scale * K_published`.

    The discriminating test for the semantics: scaling the whole matrix would also scale
    cx/cy (moving the principal point) and the homogeneous 1, neither of which a focal
    error does. Both operations agree at focal_scale == 1.0, so only a non-unit scale
    tells them apart.
    """
    calib = RuntimeCalibration(focal_scale=1.058)
    K_used = calib.resolve_K(K)
    assert not np.allclose(K_used, 1.058 * np.asarray(K, dtype=np.float64))
    expected = np.asarray(K, dtype=np.float64).copy()
    expected[0, 0] *= 1.058
    expected[1, 1] *= 1.058
    assert np.array_equal(K_used, expected)
    assert K_used[2, 2] == 1.0  # the homogeneous row is untouched


def test_estimator_does_not_alias_the_caller_s_K():
    """B changed `self.K` from a possible view of the caller's array to always a copy."""
    K_mutable = np.array(K, dtype=np.float64)
    est = TargetEstimator(K=K_mutable, dist=np.zeros(5), marker_size_m=MARKER_SIZE_M)
    K_mutable[0, 0] = 1.0
    assert est.K[0, 0] == 2200.0
    assert est.K_published[0, 0] == 2200.0


def test_runtime_calibration_is_not_imported_by_the_training_or_sim_path():
    """The architectural guarantee behind the two-master rule.

    A measured calibration cannot reach the policy's observation, the pointing reward or
    the visibility flag if nothing under `training/` can even see the module. This is
    cheaper and stronger than testing those terms individually — they need a live
    IsaacLab env — and it fails the moment someone wires the override into sim.
    """
    training = Path(__file__).resolve().parents[2] / "training"
    assert training.is_dir(), f"expected the training package at {training}"
    offenders = [
        py for py in training.rglob("*.py")
        if "runtime_calibration" in py.read_text() or "RuntimeCalibration" in py.read_text()
    ]
    assert not offenders, (
        "the training/sim path must never see the measured-calibration override; found it "
        f"referenced in: {[str(p) for p in offenders]}"
    )


def test_training_camera_constant_is_still_the_estimator_s_nominal():
    """geometry's constant and the training env's ZED_OPTICAL_OFFSET_* must stay equal.

    `test_geometry.py` already asserts this; repeated here from the calibration side because
    THIS is the invariant that makes 'nominal == what the policy trained against' true. If
    B ever caused the two to drift, the two-master rule would be meaningless.
    """
    cfg = (Path(__file__).resolve().parents[2] / "training" / "dual_piper_teacher_env_cfg.py")
    tree = ast.parse(cfg.read_text())
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            name = getattr(node.targets[0], "id", None)
            if name in ("ZED_OPTICAL_OFFSET_POS", "ZED_OPTICAL_OFFSET_QUAT"):
                found[name] = ast.literal_eval(node.value)
    assert set(found) == {"ZED_OPTICAL_OFFSET_POS", "ZED_OPTICAL_OFFSET_QUAT"}, found
    assert found["ZED_OPTICAL_OFFSET_POS"] == geometry.LEFT_LINK6_TO_OPTICAL_POS
    assert found["ZED_OPTICAL_OFFSET_QUAT"] == geometry.LEFT_LINK6_TO_OPTICAL_QUAT_WXYZ


def test_loader_rejects_a_file_that_is_not_an_npz(tmp_path):
    path = tmp_path / "truncated.npz"
    path.write_bytes(b"not a zip archive")
    with pytest.raises(ValueError, match="not a readable .npz archive"):
        load_handeye_npz(path)


def test_loader_rejects_a_malformed_transform(tmp_path):
    wrong_shape = tmp_path / "wrong_shape.npz"
    with open(wrong_shape, "wb") as handle:
        np.savez(handle, T_link6_cam=np.eye(3), usable=np.array(True),
                 usable_note=np.array(""))
    with pytest.raises(ValueError, match=r"expected \(4, 4\)"):
        load_handeye_npz(wrong_shape)

    non_finite = tmp_path / "non_finite.npz"
    with open(non_finite, "wb") as handle:
        np.savez(handle, T_link6_cam=np.full((4, 4), np.nan), usable=np.array(True),
                 usable_note=np.array(""))
    with pytest.raises(ValueError, match="non-finite"):
        load_handeye_npz(non_finite)


def test_every_rejection_names_the_file_and_a_remedy(tmp_path):
    """A rejection an operator cannot act on is a rejection that gets worked around."""
    from isaac_so_arm101.perception.tests import test_runtime_calibration as self_mod  # noqa: F401

    cases = []
    capture_only = tmp_path / "capture_only.npz"
    _save_capture_only(capture_only)
    cases.append(capture_only)

    unusable = _write_solved_npz(tmp_path / "unusable.npz", MEASURED_T, usable=False, note="x")
    cases.append(unusable)

    no_verdict = tmp_path / "no_verdict.npz"
    with open(no_verdict, "wb") as handle:
        np.savez(handle, T_link6_cam=MEASURED_T, has_solve=np.array(True))
    cases.append(no_verdict)

    not_npz = tmp_path / "not_npz.npz"
    not_npz.write_bytes(b"nope")
    cases.append(not_npz)

    remedies = ("--solve-from", "Re-capture", "re-capture", "require_usable=False", "re-solve")
    for path in cases:
        with pytest.raises(ValueError) as exc:
            load_handeye_npz(path)
        message = str(exc.value)
        assert str(path) in message, f"{path.name}: error does not name the file:\n{message}"
        assert any(r in message for r in remedies), \
            f"{path.name}: error offers no remedy:\n{message}"
