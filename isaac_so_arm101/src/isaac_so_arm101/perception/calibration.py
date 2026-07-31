"""Eye-in-hand hand-eye calibration (AX=XB) and calibration pose-set quality metrics.

Literature note (motivating `pose_set_quality`): hand-eye calibration accuracy
is dominated by the ROTATIONAL diversity of the calibration poses, not their
count — poses that only translate (or only rotate about one axis) leave the
system under-constrained even with many samples.
"""

from __future__ import annotations

from itertools import combinations

import cv2
import numpy as np

_METHOD_FLAGS = {
    "tsai": cv2.CALIB_HAND_EYE_TSAI,
    "park": cv2.CALIB_HAND_EYE_PARK,
    "horaud": cv2.CALIB_HAND_EYE_HORAUD,
    "andreff": cv2.CALIB_HAND_EYE_ANDREFF,
    "daniilidis": cv2.CALIB_HAND_EYE_DANIILIDIS,
}


def _rotation_angle_deg(R: np.ndarray) -> float:
    cos_theta = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def _rotation_axis(R: np.ndarray) -> np.ndarray | None:
    """Unit rotation axis of `R`, or None if the rotation angle is ~0 (axis undefined)."""
    angle = np.radians(_rotation_angle_deg(R))
    if angle < np.radians(1.0):
        return None
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    norm = np.linalg.norm(axis)
    if norm < 1e-9:
        return None
    return axis / norm


def solve_hand_eye(
    T_base_link6_list: list[np.ndarray],
    T_cam_marker_list: list[np.ndarray],
    methods: tuple[str, ...] = ("tsai", "daniilidis", "park"),
) -> dict:
    """Solve eye-in-hand AX=XB for `T_link6_cam` with each of `methods`.

    Returns per-method `T_link6_cam` estimates plus pairwise disagreement
    (rotation deg, translation mm) — cross-method agreement is the sanity
    metric when there's no independent ground truth.
    """
    if len(T_base_link6_list) != len(T_cam_marker_list):
        raise ValueError("T_base_link6_list and T_cam_marker_list must have the same length")
    if len(T_base_link6_list) < 3:
        raise ValueError("hand-eye calibration needs at least 3 pose pairs")

    R_gripper2base = [T[:3, :3] for T in T_base_link6_list]
    t_gripper2base = [T[:3, 3] for T in T_base_link6_list]
    R_target2cam = [T[:3, :3] for T in T_cam_marker_list]
    t_target2cam = [T[:3, 3] for T in T_cam_marker_list]

    per_method = {}
    for name in methods:
        flag = _METHOD_FLAGS[name]
        R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
            R_gripper2base, t_gripper2base, R_target2cam, t_target2cam, method=flag
        )
        T = np.eye(4)
        T[:3, :3] = R_cam2gripper
        T[:3, 3] = t_cam2gripper.ravel()
        per_method[name] = T

    pairwise_disagreement = {}
    for name_a, name_b in combinations(per_method.keys(), 2):
        Ta, Tb = per_method[name_a], per_method[name_b]
        rel_R = Ta[:3, :3].T @ Tb[:3, :3]
        pairwise_disagreement[f"{name_a}_vs_{name_b}"] = {
            "rotation_deg": _rotation_angle_deg(rel_R),
            "translation_mm": float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3]) * 1000.0),
        }

    return {"per_method": per_method, "pairwise_disagreement": pairwise_disagreement}


def pose_set_quality(
    T_base_link6_list: list[np.ndarray],
    min_rotation_deg: float = 60.0,
    min_axis_diversity: float = 0.05,
) -> dict:
    """Rotation-diversity / translation-spread report for a candidate calibration pose set.

    `axis_diversity` is the smallest eigenvalue of the mean outer product of
    (sign-ambiguous) pairwise rotation axes — near 0 means the axes are
    coplanar (poorly conditioned), ~1/3 means isotropic (well conditioned).
    """
    n = len(T_base_link6_list)
    Rs = [T[:3, :3] for T in T_base_link6_list]
    ts = np.array([T[:3, 3] for T in T_base_link6_list])

    pairwise_rot_deg = []
    axes = []
    for Ra, Rb in combinations(Rs, 2):
        Rel = Ra.T @ Rb
        pairwise_rot_deg.append(_rotation_angle_deg(Rel))
        axis = _rotation_axis(Rel)
        if axis is not None:
            axes.append(axis)

    max_rot = float(max(pairwise_rot_deg)) if pairwise_rot_deg else 0.0
    min_rot = float(min(pairwise_rot_deg)) if pairwise_rot_deg else 0.0
    translation_spread_m = float(np.linalg.norm(ts.max(axis=0) - ts.min(axis=0))) if n > 0 else 0.0

    if axes:
        M = np.mean([np.outer(a, a) for a in axes], axis=0)
        axis_diversity = float(np.linalg.eigvalsh(M).min())
    else:
        axis_diversity = 0.0

    warnings = []
    if max_rot < min_rotation_deg:
        warnings.append(f"max pairwise rotation {max_rot:.1f} deg < {min_rotation_deg:.0f} deg - insufficient rotational diversity")
    if axis_diversity < min_axis_diversity:
        warnings.append(f"rotation axes are nearly coplanar (axis_diversity={axis_diversity:.3f}) - insufficient axis diversity")

    return {
        "n_poses": n,
        "max_pairwise_rotation_deg": max_rot,
        "min_pairwise_rotation_deg": min_rot,
        "translation_spread_m": translation_spread_m,
        "axis_diversity": axis_diversity,
        "warnings": warnings,
        "ok": len(warnings) == 0,
    }
