"""Tests for calibration.py: synthetic AX=XB recovery + pose_set_quality."""

from __future__ import annotations

import numpy as np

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
