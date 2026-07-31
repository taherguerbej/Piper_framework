"""Tests for geometry.py: transform helpers + the fixed camera-mount offset.

`test_zed_offset_matches_training_constant` cross-checks
geometry.LEFT_LINK6_TO_OPTICAL_POS/QUAT against the actual training-package
source file with `ast` (no isaaclab import — that package needs a running
Isaac Sim app to import cleanly, which this hardware-free test suite must
not depend on).
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from isaac_so_arm101.perception import geometry

TRAINING_ENV_CFG_PATH = (
    Path(__file__).resolve().parents[2] / "training" / "dual_piper_teacher_env_cfg.py"
)


def _load_training_zed_constants() -> dict[str, tuple]:
    tree = ast.parse(TRAINING_ENV_CFG_PATH.read_text())
    values = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("ZED_OPTICAL_OFFSET_POS", "ZED_OPTICAL_OFFSET_QUAT"):
                values[name] = ast.literal_eval(node.value)
    return values


def test_zed_offset_matches_training_constant():
    values = _load_training_zed_constants()
    assert values["ZED_OPTICAL_OFFSET_POS"] == geometry.LEFT_LINK6_TO_OPTICAL_POS
    assert values["ZED_OPTICAL_OFFSET_QUAT"] == geometry.LEFT_LINK6_TO_OPTICAL_QUAT_WXYZ


def test_quat_matrix_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        R = geometry.quat_wxyz_to_matrix(q)
        q_back = geometry.matrix_to_quat_wxyz(R)
        # q and -q represent the identical rotation - compare up to overall sign.
        assert np.allclose(q, q_back, atol=1e-8) or np.allclose(q, -q_back, atol=1e-8)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-10)
        assert np.isclose(np.linalg.det(R), 1.0, atol=1e-10)


def test_pose_matrix_roundtrip():
    pos = np.array([0.1, -0.2, 0.3])
    quat = np.array([0.92388, 0.0, 0.0, -0.38268])
    T = geometry.pose_to_matrix(pos, quat)
    pos_back, quat_back = geometry.matrix_to_pose(T)
    assert np.allclose(pos, pos_back)
    assert np.allclose(quat, quat_back, atol=1e-5) or np.allclose(quat, -quat_back, atol=1e-5)


def test_invert_transform():
    rng = np.random.default_rng(1)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    T = np.eye(4)
    T[:3, :3] = geometry.axis_angle_to_matrix(axis, 0.7)
    T[:3, 3] = [0.1, 0.2, 0.3]
    T_inv = geometry.invert_transform(T)
    assert np.allclose(T @ T_inv, np.eye(4), atol=1e-10)
    assert np.allclose(T_inv @ T, np.eye(4), atol=1e-10)


def test_compose_transforms_matches_matmul():
    rng = np.random.default_rng(2)

    def random_T():
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        T = np.eye(4)
        T[:3, :3] = geometry.axis_angle_to_matrix(axis, rng.uniform(0, np.pi))
        T[:3, 3] = rng.uniform(-1, 1, size=3)
        return T

    A, B, C = random_T(), random_T(), random_T()
    assert np.allclose(geometry.compose_transforms(A, B, C), A @ B @ C)


def test_transform_point_single_and_batch():
    T = geometry.pose_to_matrix((1.0, 2.0, 3.0), (1.0, 0.0, 0.0, 0.0))
    p = np.array([1.0, 0.0, 0.0])
    assert np.allclose(geometry.transform_point(T, p), [2.0, 2.0, 3.0])

    pts = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    expected = np.array([[2.0, 2.0, 3.0], [1.0, 3.0, 3.0]])
    assert np.allclose(geometry.transform_point(T, pts), expected)


def test_backproject_matches_pinhole_model():
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    depth = 2.0
    p = geometry.backproject((320.0, 240.0), depth, K)
    assert np.allclose(p, [0.0, 0.0, depth])

    p2 = geometry.backproject((620.0, 240.0), depth, K)
    assert np.isclose(p2[0], (620.0 - 320.0) / 600.0 * depth)
    assert np.isclose(p2[2], depth)


def test_T_link6_optical_is_rigid():
    T = geometry.T_link6_optical()
    assert T.shape == (4, 4)
    R = T[:3, :3]
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-6)
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-6)
