"""Tests for detector.py against synthetic renders (no hardware)."""

from __future__ import annotations

import numpy as np

from isaac_so_arm101.perception import detector, synthetic

K = np.array([[2200.0, 0.0, 960.0], [0.0, 2200.0, 540.0], [0.0, 0.0, 1.0]])
IMAGE_SIZE = (1080, 1920)
MARKER_SIZE_M = 0.09


def test_detect_marker_returns_none_on_blank_image():
    blank = np.full((480, 640, 3), 128, dtype=np.uint8)
    assert detector.detect_marker(blank, K, np.zeros(5), MARKER_SIZE_M) is None


def test_detect_marker_finds_synthetic_marker():
    rng = np.random.default_rng(0)
    T_cam_marker = synthetic.sample_camera_marker_pose(rng, MARKER_SIZE_M, K, IMAGE_SIZE)
    rgb, _depth = synthetic.render_marker_view(T_cam_marker, K, MARKER_SIZE_M, IMAGE_SIZE)

    result = detector.detect_marker(rgb, K, np.zeros(5), MARKER_SIZE_M)
    assert result is not None
    assert result.marker_id == 0
    assert result.corners_px.shape == (4, 2)
    assert result.reprojection_error_px < 1.0

    pos_err = np.linalg.norm(result.T_cam_marker[:3, 3] - T_cam_marker[:3, 3])
    assert pos_err < 0.005  # 5 mm, single easy-ish sample


def test_detect_marker_pose_accuracy_over_random_samples():
    rng = np.random.default_rng(3)
    errs = []
    for _ in range(30):
        T_cam_marker = synthetic.sample_camera_marker_pose(rng, MARKER_SIZE_M, K, IMAGE_SIZE)
        rgb, _depth = synthetic.render_marker_view(T_cam_marker, K, MARKER_SIZE_M, IMAGE_SIZE)
        result = detector.detect_marker(rgb, K, np.zeros(5), MARKER_SIZE_M)
        assert result is not None
        errs.append(np.linalg.norm(result.T_cam_marker[:3, 3] - T_cam_marker[:3, 3]))

    errs = np.array(errs)
    assert errs.mean() < 0.002  # 2 mm mean
