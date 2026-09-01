"""Tests for calibration.py: synthetic AX=XB recovery + pose_set_quality."""

from __future__ import annotations

import numpy as np
import pytest

from isaac_so_arm101.perception import calibration, geometry


def _random_pose(rng: np.random.Generator) -> np.ndarray:
    pos = rng.uniform([-0.1, -0.3, 0.1], [0.3, 0.1, 0.4])
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    angle = rng.uniform(0.3, 1.3)
    T = np.eye(4)
    T[:3, :3] = geometry.axis_angle_to_matrix(axis, angle)
    T[:3, 3] = pos
    return T


def _synthetic_calibration_set(rng: np.random.Generator, n: int, noise_pos_m: float = 0.0, noise_rot_deg: float = 0.0):
    T_link6_cam_gt = geometry.pose_to_matrix((0.05, -0.02, 0.03), (0.92388, 0.0, 0.0, -0.38268))
    T_base_marker = geometry.pose_to_matrix((0.4, 0.0, 0.3), (1.0, 0.0, 0.0, 0.0))

    T_base_link6_list = [_random_pose(rng) for _ in range(n)]
    T_cam_marker_list = []
    for T_base_link6 in T_base_link6_list:
        T_cam_marker = (
            geometry.invert_transform(T_link6_cam_gt)
            @ geometry.invert_transform(T_base_link6)
            @ T_base_marker
        )
        if noise_pos_m > 0 or noise_rot_deg > 0:
            T_cam_marker = T_cam_marker.copy()
            T_cam_marker[:3, 3] += rng.normal(scale=noise_pos_m, size=3)
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            noise_R = geometry.axis_angle_to_matrix(axis, np.radians(rng.normal(scale=noise_rot_deg)))
            T_cam_marker[:3, :3] = noise_R @ T_cam_marker[:3, :3]
        T_cam_marker_list.append(T_cam_marker)

    return T_link6_cam_gt, T_base_link6_list, T_cam_marker_list


def test_solve_hand_eye_recovers_ground_truth_noiseless():
    rng = np.random.default_rng(0)
    T_link6_cam_gt, T_base_link6_list, T_cam_marker_list = _synthetic_calibration_set(rng, 20)

    result = calibration.solve_hand_eye(T_base_link6_list, T_cam_marker_list)
    for name, T in result["per_method"].items():
        pos_err_mm = np.linalg.norm(T[:3, 3] - T_link6_cam_gt[:3, 3]) * 1000.0
        rot_err_deg = calibration._rotation_angle_deg(T[:3, :3].T @ T_link6_cam_gt[:3, :3])
        assert pos_err_mm < 1.0, f"{name}: {pos_err_mm} mm"
        assert rot_err_deg < 0.1, f"{name}: {rot_err_deg} deg"

    for pair, disagreement in result["pairwise_disagreement"].items():
        assert disagreement["translation_mm"] < 1.0, pair
        assert disagreement["rotation_deg"] < 0.1, pair


def test_solve_hand_eye_degrades_gracefully_with_noise():
    rng = np.random.default_rng(1)
    T_link6_cam_gt, T_base_link6_list, T_cam_marker_list = _synthetic_calibration_set(
        rng, 25, noise_pos_m=0.002, noise_rot_deg=0.5
    )

    result = calibration.solve_hand_eye(T_base_link6_list, T_cam_marker_list)
    for name, T in result["per_method"].items():
        pos_err_mm = np.linalg.norm(T[:3, 3] - T_link6_cam_gt[:3, 3]) * 1000.0
        rot_err_deg = calibration._rotation_angle_deg(T[:3, :3].T @ T_link6_cam_gt[:3, :3])
        assert np.isfinite(pos_err_mm) and np.isfinite(rot_err_deg)
        assert pos_err_mm < 20.0, f"{name}: {pos_err_mm} mm"  # degraded but bounded, not blown up
        assert rot_err_deg < 5.0, f"{name}: {rot_err_deg} deg"


def test_pose_set_quality_flags_degenerate_translation_only_set():
    rng = np.random.default_rng(2)
    degenerate = []
    R0 = np.eye(3)
    for _ in range(10):
        T = np.eye(4)
        T[:3, :3] = R0
        T[:3, 3] = rng.uniform([-0.1, -0.3, 0.1], [0.3, 0.1, 0.4])
        degenerate.append(T)

    report = calibration.pose_set_quality(degenerate)
    assert not report["ok"]
    assert len(report["warnings"]) >= 1


def test_pose_set_quality_accepts_diverse_set():
    rng = np.random.default_rng(3)
    diverse = [_random_pose(rng) for _ in range(20)]
    report = calibration.pose_set_quality(diverse)
    assert report["ok"], report["warnings"]
    assert report["max_pairwise_rotation_deg"] >= 60.0


# ---------------------------------------------------------------------------
# leave_one_out_handeye — generalization / influence, a separate axis from the
# cross-method agreement and pose-set conditioning checked above.
# ---------------------------------------------------------------------------


def test_leave_one_out_noiseless_residuals_are_near_numerical_precision():
    """A perfectly consistent set must predict every held-out view essentially exactly.

    This is the calibration of the metric itself: if a noiseless set produced non-trivial
    residuals, the prediction algebra or the board-pose consensus would be wrong, and every
    later number would be measuring the implementation rather than the data.
    """
    rng = np.random.default_rng(0)
    _, T_base_link6_list, T_cam_marker_list = _synthetic_calibration_set(rng, 16)

    loo = calibration.leave_one_out_handeye(T_base_link6_list, T_cam_marker_list)

    assert loo["n_samples"] == 16
    assert loo["n_successful"] == 16
    assert loo["all_folds_succeeded"] is True
    assert loo["failures"] == []
    assert loo["max_translation_mm"] < 1e-6, loo["translation_residuals_mm"]
    # Rotation gets a looser floor than translation on purpose. `_rotation_angle_deg` uses
    # arccos((trace-1)/2), and arccos' derivative diverges at 1, so an eps-level error in
    # the trace surfaces as ~degrees(sqrt(2*eps)) = 1.2e-6 deg. Measured: identical
    # rotations round-tripped through the same matrix product give up to 1.7e-6 deg, and
    # this set peaks at 2.1e-6 deg while translation is at 6e-13 mm. That is the metric's
    # readout floor, not an error in the prediction; 1e-4 deg is ~50x it and is 1.7 um of
    # lateral error at 1 m, i.e. physically meaningless.
    assert loo["max_rotation_deg"] < 1e-4, loo["rotation_residuals_deg"]
    # Influence: dropping any single pose barely moves the answer on a consistent set.
    assert max(loo["x_shift_mm"]) < 1e-6
    assert max(loo["x_shift_deg"]) < 1e-6


def test_leave_one_out_with_noise_stays_bounded_and_sensible():
    rng = np.random.default_rng(1)
    _, T_base_link6_list, T_cam_marker_list = _synthetic_calibration_set(
        rng, 18, noise_pos_m=0.002, noise_rot_deg=0.5
    )

    loo = calibration.leave_one_out_handeye(T_base_link6_list, T_cam_marker_list)

    assert loo["all_folds_succeeded"] is True
    assert all(np.isfinite(v) for v in loo["translation_residuals_mm"])
    assert all(np.isfinite(v) for v in loo["rotation_residuals_deg"])
    # Degraded but not blown up, and comfortably above the noiseless floor - i.e. the
    # metric responds to input noise rather than reporting a constant.
    assert loo["median_translation_mm"] > 0.1
    assert loo["max_translation_mm"] < 60.0, loo["translation_residuals_mm"]
    assert loo["max_rotation_deg"] < 10.0, loo["rotation_residuals_deg"]
    assert loo["worst_pose_index"] in range(18)


def test_leave_one_out_rejects_an_insufficient_pose_set():
    rng = np.random.default_rng(2)
    _, A, B = _synthetic_calibration_set(rng, 3)
    with pytest.raises(ValueError, match=r">= 4 pose pairs"):
        calibration.leave_one_out_handeye(A, B)

    with pytest.raises(ValueError, match="same length"):
        calibration.leave_one_out_handeye(A, B[:-1])

    with pytest.raises(ValueError, match="unknown method"):
        calibration.leave_one_out_handeye(*_synthetic_calibration_set(rng, 6)[1:], method="nope")


def test_leave_one_out_survives_a_degenerate_rotation_free_pose_set():
    """A translation-only set is under-conditioned; LOO must fail cleanly, not explode.

    Conditioning is `pose_set_quality`'s job and stays there — the point here is only that
    this function returns a usable structure instead of raising or emitting NaNs into the
    statistics.
    """
    rng = np.random.default_rng(3)
    R0 = geometry.axis_angle_to_matrix(np.array([0.0, 0.0, 1.0]), 0.4)
    A, B = [], []
    T_link6_cam_gt = geometry.pose_to_matrix((0.05, -0.02, 0.03), (0.92388, 0.0, 0.0, -0.38268))
    T_base_marker = geometry.pose_to_matrix((0.4, 0.0, 0.3), (1.0, 0.0, 0.0, 0.0))
    for _ in range(8):
        T = np.eye(4)
        T[:3, :3] = R0  # identical orientation for every pose: no rotational diversity
        T[:3, 3] = rng.uniform([-0.1, -0.3, 0.1], [0.3, 0.1, 0.4])
        A.append(T)
        B.append(geometry.invert_transform(T_link6_cam_gt) @ geometry.invert_transform(T) @ T_base_marker)

    loo = calibration.leave_one_out_handeye(A, B)

    assert loo["n_samples"] == 8
    for value in loo["translation_residuals_mm"] + loo["rotation_residuals_deg"]:
        assert value is None or np.isfinite(value)
    for key in ("mean_translation_mm", "max_rotation_deg"):
        assert loo[key] is None or np.isfinite(loo[key])
    # And the conditioning failure is still reported by the check that owns it.
    assert not calibration.pose_set_quality(A)["ok"]


def test_leave_one_out_identifies_a_single_corrupted_pose():
    """The outlier's OWN fold is the one that fails: the clean N-1 predict what it should
    have seen, and the corrupted measurement disagrees."""
    rng = np.random.default_rng(4)
    _, A, B = _synthetic_calibration_set(rng, 14)

    bad = 9
    B = [T.copy() for T in B]
    B[bad][:3, 3] += np.array([0.03, -0.02, 0.015])  # ~3.9 cm, a plausible bad detection
    axis = np.array([0.0, 1.0, 0.0])
    B[bad][:3, :3] = geometry.axis_angle_to_matrix(axis, np.radians(4.0)) @ B[bad][:3, :3]

    loo = calibration.leave_one_out_handeye(A, B)

    assert loo["worst_pose_index"] == bad, loo["translation_residuals_mm"]
    others = [v for i, v in enumerate(loo["translation_residuals_mm"]) if i != bad]
    assert loo["translation_residuals_mm"][bad] > 10.0 * float(np.median(others)), (
        f"corrupted pose {bad} residual {loo['translation_residuals_mm'][bad]:.3f} mm vs "
        f"median {np.median(others):.3f} mm - not separated enough to be useful"
    )
    # It is also the highest-influence pose: dropping it moves the answer most.
    assert int(np.argmax(loo["x_shift_mm"])) == bad


def test_leave_one_out_reports_no_verdict():
    """Measurements only. An acceptance threshold for this rig does not exist yet, and
    baking a guess in here would freeze it into the pipeline."""
    rng = np.random.default_rng(5)
    _, A, B = _synthetic_calibration_set(rng, 8)
    loo = calibration.leave_one_out_handeye(A, B)
    for forbidden in ("ok", "usable", "pass", "passed", "verdict", "acceptable"):
        assert forbidden not in loo, f"leave_one_out_handeye must not emit a verdict ({forbidden!r})"
