"""EstimatorTargetSource — the seam between perception and this deploy script.

Run in the oscbf conda env (the module imports jax/cbfpy/pybullet):
    /mnt/data/miniconda3/envs/oscbf/bin/python -m pytest oscbf/dual_arm/tests/ -q

What is worth testing here is not the estimator (that has its own suite next door) but the
three things this glue layer can get wrong on its own: the base->rig frame conversion, the
pre-detection regime, and whether a measured calibration actually reaches the estimator.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

sys.path.insert(0, "/mnt/data/oscbf-piper-fork")

from oscbf.dual_arm.dual_policy_deploy import EstimatorTargetSource  # noqa: E402

from isaac_so_arm101.perception import fk, geometry  # noqa: E402
from isaac_so_arm101.perception.estimator import DEFAULT_PRIOR_POINT_BASE, TargetEstimator  # noqa: E402
from isaac_so_arm101.perception.runtime_calibration import RuntimeCalibration  # noqa: E402
from isaac_so_arm101.perception.synthetic import render_marker_view, sample_camera_marker_pose  # noqa: E402

K = np.array([[2200.0, 0.0, 960.0], [0.0, 2200.0, 540.0], [0.0, 0.0, 1.0]])
IMAGE_SIZE = (1080, 1920)
MARKER_SIZE_M = 0.09
OFFSET_LEFT = np.array([0.0, +0.15, 0.0])  # training frame, as dual_policy_deploy redefines it


def _frame_and_joints(seed: int = 0):
    rng = np.random.default_rng(seed)
    T_cam_marker = sample_camera_marker_pose(rng, MARKER_SIZE_M, K, IMAGE_SIZE)
    rgb, depth = render_marker_view(T_cam_marker, K, MARKER_SIZE_M, IMAGE_SIZE)
    lower, upper = fk.joint_limits()
    return rgb, depth, rng.uniform(lower, upper)


def test_reports_the_estimator_s_own_prior_before_any_frame():
    src = EstimatorTargetSource(lambda: None, lambda: np.zeros(6), OFFSET_LEFT, MARKER_SIZE_M)
    point, staleness = src.update()
    assert staleness == TargetEstimator.STALENESS_CAP
    assert np.allclose(point, np.asarray(DEFAULT_PRIOR_POINT_BASE) + OFFSET_LEFT)


def test_waits_when_rgb_arrived_but_depth_has_not():
    rgb, _depth, q = _frame_and_joints()
    src = EstimatorTargetSource(lambda: (rgb, None, K), lambda: q, OFFSET_LEFT, MARKER_SIZE_M)
    point, staleness = src.update()
    assert staleness == TargetEstimator.STALENESS_CAP
    assert np.allclose(point, np.asarray(DEFAULT_PRIOR_POINT_BASE) + OFFSET_LEFT)


def test_converts_base_frame_to_rig_frame():
    """The whole reason this class exists: point_world = point_base + offset_left."""
    rgb, depth, q = _frame_and_joints()
    src = EstimatorTargetSource(lambda: (rgb, depth, K), lambda: q, OFFSET_LEFT, MARKER_SIZE_M)
    point_world, staleness = src.update()
    assert staleness == 0

    reference = TargetEstimator(K=K, dist=np.zeros(5), marker_size_m=MARKER_SIZE_M)
    expected_base = reference.update(rgb, depth, q).point_base
    assert np.allclose(point_world, expected_base + OFFSET_LEFT, atol=1e-12)
    # And the conversion is signed the way the rig is, not mirrored: +y offset moves +y.
    assert point_world[1] == pytest.approx(expected_base[1] + 0.15, abs=1e-12)


def test_offset_left_has_no_default():
    """A default is one careless import away from mirroring every target 30 cm."""
    with pytest.raises(TypeError):
        EstimatorTargetSource(lambda: None, lambda: np.zeros(6), marker_size_m=MARKER_SIZE_M)


def test_calibration_reaches_the_estimator():
    rgb, depth, q = _frame_and_joints(seed=5)
    measured = geometry.pose_to_matrix((-0.07, 0.005, 0.04), (0.92388, 0.0, 0.0, -0.38268))
    calib = RuntimeCalibration(T_link6_cam=measured, source="unit-test")

    src_nom = EstimatorTargetSource(lambda: (rgb, depth, K), lambda: q, OFFSET_LEFT, MARKER_SIZE_M)
    src_cal = EstimatorTargetSource(lambda: (rgb, depth, K), lambda: q, OFFSET_LEFT, MARKER_SIZE_M,
                                    calibration=calib)
    p_nom, _ = src_nom.update()
    p_cal, _ = src_cal.update()

    assert np.array_equal(src_cal._estimator.T_link6_cam, measured)
    assert np.linalg.norm(p_cal - p_nom) > 1e-3


def test_estimator_is_built_once_not_per_frame():
    """Rebuilding per frame would silently reset acquisition state and staleness."""
    rgb, depth, q = _frame_and_joints(seed=9)
    src = EstimatorTargetSource(lambda: (rgb, depth, K), lambda: q, OFFSET_LEFT, MARKER_SIZE_M)
    src.update()
    first = src._estimator
    src.update()
    assert src._estimator is first
    assert src._n_updates == 2


def test_holds_last_estimate_when_the_marker_disappears():
    """Matches the trained regime: a miss after acquisition holds and ages, never resets."""
    rgb, depth, q = _frame_and_joints(seed=11)
    blank = np.full((IMAGE_SIZE[0], IMAGE_SIZE[1], 3), 200, dtype=np.uint8)
    frames = [(rgb, depth, K), (blank, depth, K), (blank, depth, K)]
    src = EstimatorTargetSource(lambda: frames.pop(0), lambda: q, OFFSET_LEFT, MARKER_SIZE_M)

    seen, s0 = src.update()
    assert s0 == 0
    held1, s1 = src.update()
    held2, s2 = src.update()
    assert (s1, s2) == (1, 2)
    assert np.array_equal(seen, held1) and np.array_equal(held1, held2)


# ---------------------------------------------------------------------------
# The two-master invariant, against the REAL observation builder
# ---------------------------------------------------------------------------


def test_policy_facing_camera_pose_is_identical_while_a_calibration_is_live():
    """The observation must not move when the estimator is running on a measured mount.

    This calls `DualPolicyObsBuilder._left_camera_pose_world` itself rather than a replica.
    It is the deploy-side twin of the 51D `left_camera_frame_pose` term, and the only place
    in this builder that touches the camera transform at all (the other obs terms are joint
    state, commands and inter-arm distance), so holding it fixed holds the policy-facing
    camera geometry fixed.

    The robots are None on purpose: this method uses only `_fk`, `_geometry` and
    `offset_left`, so constructing pybullet models would add a minute of import for nothing.
    """
    from oscbf.dual_arm.dual_policy_deploy import DualPolicyObsBuilder

    rgb, depth, q = _frame_and_joints(seed=13)
    builder = DualPolicyObsBuilder(None, None, offset_left=OFFSET_LEFT,
                                   offset_right=-OFFSET_LEFT)
    pos_before, quat_before = builder._left_camera_pose_world(q)

    measured = geometry.pose_to_matrix((-0.07, 0.005, 0.04), (0.92388, 0.0, 0.0, -0.38268))
    calib = RuntimeCalibration(T_link6_cam=measured, focal_scale=1.058, source="unit-test")
    est = TargetEstimator(K=K, dist=np.zeros(5), marker_size_m=MARKER_SIZE_M, calibration=calib)
    estimate = est.update(rgb, depth, q)

    # Not vacuous: the override really is in force on the estimator side.
    assert np.array_equal(est.T_link6_cam, measured)
    assert estimate.valid
    assert not np.allclose(est.T_link6_cam, geometry.T_link6_optical())

    pos_after, quat_after = builder._left_camera_pose_world(q)
    assert np.array_equal(pos_before, pos_after)
    assert np.array_equal(quat_before, quat_after)

    # ... and it still equals the nominal chain, not merely "unchanged".
    expected = fk.left_base_to_link6(q) @ geometry.T_link6_optical()
    exp_pos, exp_quat = geometry.matrix_to_pose(expected)
    assert np.array_equal(pos_after, exp_pos + OFFSET_LEFT)
    assert np.array_equal(quat_after, exp_quat)
