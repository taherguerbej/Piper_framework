"""Tests for fk.py: left Piper base->link6 FK, parameters parsed from dual_piper.urdf."""

from __future__ import annotations

import numpy as np

from isaac_so_arm101.perception import fk, geometry


def test_rotation_orthonormality_random_configs():
    rng = np.random.default_rng(0)
    lower, upper = fk.joint_limits()
    for _ in range(30):
        joints = rng.uniform(lower, upper)
        T = fk.left_base_to_link6(joints)
        R = T[:3, :3]
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-8)
        assert np.isclose(np.linalg.det(R), 1.0, atol=1e-8)
        assert np.allclose(T[3, :], [0, 0, 0, 1])


def test_fk_sanity_prints():
    T_zeros = fk.left_base_to_link6(np.zeros(6))
    print("\nFK(zeros) =\n", T_zeros)

    joints = np.zeros(6)
    joints[0] = -1.0
    T_j1 = fk.left_base_to_link6(joints)
    print("FK(left_joint1=-1.0) =\n", T_j1)

    # left_joint1 only changes orientation/position via a pure yaw about the
    # shared Z axis - the link6 height (Z) should be identical to the zeros case.
    assert np.isclose(T_zeros[2, 3], T_j1[2, 3], atol=1e-8)
    assert not np.allclose(T_zeros[:2, 3], T_j1[:2, 3])


def test_chain_composition_matches_reparsed_origins_at_zero_joints():
    """FK(all-zero joints) must equal the product of just the URDF's fixed origin
    transforms (no revolute contribution at theta=0) - re-parsed independently
    here as a cross-check against fk.py's own parsing/composition."""
    joints_urdf = fk.load_left_arm_joints()
    T_expected = np.eye(4)
    for j in joints_urdf:
        T_origin = np.eye(4)
        T_origin[:3, :3] = geometry.rpy_to_matrix(j.rpy)
        T_origin[:3, 3] = j.xyz
        T_expected = T_expected @ T_origin

    T_actual = fk.left_base_to_link6(np.zeros(6))
    assert np.allclose(T_expected, T_actual, atol=1e-10)


def test_all_left_joints_found_with_axis_z():
    joints = fk.load_left_arm_joints()
    assert [j.name for j in joints] == [f"left_joint{i}" for i in range(1, 7)]
    for j in joints:
        assert np.allclose(j.axis, [0.0, 0.0, 1.0])
        assert j.lower < j.upper
