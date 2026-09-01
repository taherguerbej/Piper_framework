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

from .geometry import invert_transform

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
    max_translation_spread_m: float = 0.5,
) -> dict:
    """Rotation-diversity / translation-spread report for a candidate calibration pose set.

    `axis_diversity` is the smallest eigenvalue of the mean outer product of
    (sign-ambiguous) pairwise rotation axes — near 0 means the axes are
    coplanar (poorly conditioned), ~1/3 means isotropic (well conditioned).

    Two severities, deliberately separated:

    * ``warnings`` — conditioning failures that make the AX=XB solve untrustworthy.
      These and only these drive ``ok``.
    * ``advisories`` — procedural guidance that does NOT invalidate the solve.
      ``max_translation_spread_m`` lives here: a set can be both well-conditioned
      and collected the wrong way. Hand-eye wants the wrist ROTATED about a
      fixed board, not the camera TRANSLATED across the workspace past it —
      translating trades marker-detection quality (oblique, distant, motion-blurred
      views) for rotation diversity you could have had for free. Flagging it as a
      hard failure would be wrong, since the solve may still be perfectly
      conditioned; leaving it silent lets a whole capture session go the
      wrong way unremarked.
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

    advisories = []
    if translation_spread_m > max_translation_spread_m:
        advisories.append(
            f"translation spread {translation_spread_m:.2f} m > {max_translation_spread_m:.2f} m - "
            f"pose set is translation-heavy; hand-eye wants the wrist ROTATED about a fixed "
            f"board, not the camera translated across the workspace. The solve is still "
            f"conditioned (see warnings), but marker views are likely oblique/distant"
        )

    return {
        "n_poses": n,
        "max_pairwise_rotation_deg": max_rot,
        "min_pairwise_rotation_deg": min_rot,
        "translation_spread_m": translation_spread_m,
        "axis_diversity": axis_diversity,
        "warnings": warnings,
        "advisories": advisories,
        "ok": len(warnings) == 0,
    }


# ---------------------------------------------------------------------------
# Leave-one-out validation — a SEPARATE axis from the existing checks.
#
#   solve_hand_eye's pairwise_disagreement = do the ALGORITHMS agree?
#   pose_set_quality                       = is the pose set CONDITIONED?
#   collect_handeye's pre-flip control     = is the answer near a known-wrong frame?
#   leave_one_out_handeye (here)           = does the answer GENERALIZE across poses,
#                                            or is one pose driving it?
#
# Deliberately not merged into any of the above, and deliberately verdict-free: it returns
# measurements, never a pass/fail. Three methods can agree closely on the same wrong answer
# — that is precisely the failure mode cross-method agreement cannot see and this can.
# ---------------------------------------------------------------------------


def _chordal_rotation_mean(Rs: list[np.ndarray]) -> np.ndarray:
    """L2 (chordal) mean of rotations: the arithmetic mean projected back onto SO(3).

    Averaging rotation matrices elementwise leaves SO(3); the SVD projection is the closest
    proper rotation to that average, with the reflection case handled explicitly (without
    it, a spread-out set can yield a det = -1 "rotation" that silently mirrors the frame).
    """
    M = np.sum(np.asarray(Rs, dtype=float), axis=0)
    U, _, Vt = np.linalg.svd(M)
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[2, 2] = -1.0
    return U @ D @ Vt


def _board_pose_estimate(
    T_base_link6_list: list[np.ndarray],
    T_cam_marker_list: list[np.ndarray],
    T_link6_cam: np.ndarray,
    indices,
) -> np.ndarray:
    """Consensus `T_base_marker` over `indices`, given a candidate `T_link6_cam`.

    The board is physically fixed, so `T_base_link6[j] @ X @ T_cam_marker[j]` is the same
    pose for every j — up to the errors we are trying to measure. Averaging over the whole
    training fold rather than picking one reference sample keeps the prediction from
    inheriting one arbitrary pose's noise.
    """
    Ts = [T_base_link6_list[j] @ T_link6_cam @ T_cam_marker_list[j] for j in indices]
    T = np.eye(4)
    T[:3, :3] = _chordal_rotation_mean([Ti[:3, :3] for Ti in Ts])
    T[:3, 3] = np.mean([Ti[:3, 3] for Ti in Ts], axis=0)
    return T


def leave_one_out_handeye(
    T_base_link6_list: list[np.ndarray],
    T_cam_marker_list: list[np.ndarray],
    method: str = "park",
) -> dict:
    """Hold out each pose in turn, calibrate on the rest, and score the prediction.

    For each sample i: solve AX=XB on the other N-1 samples, estimate the fixed board pose
    from those same N-1, then predict what the camera should have observed at pose i::

        T_base_marker  = T_base_link6[j] @ X @ T_cam_marker[j]      (constant over j)
        T_cam_marker_pred[i] = inv(X_i) @ inv(T_base_link6[i]) @ T_base_marker_hat

    and compare against the T_cam_marker[i] actually measured. The residual is therefore in
    the CAMERA OPTICAL frame — "how wrong would this calibration have been about a view it
    never saw" — which is the quantity a deployed estimator actually suffers.

    Two distinct things are reported, because the objective has two halves:

    * ``translation_residuals_mm`` / ``rotation_residuals_deg`` — GENERALIZATION. Does the
      solution predict a pose it was not fitted on?
    * ``x_shift_mm`` / ``x_shift_deg`` — INFLUENCE. How far does the answer itself move when
      pose i is dropped? A single pose driving the solve shows up here.

    An outlier pose shows up in the FIRST as a large residual on its own fold: the other
    N-1 samples are clean, so they predict what pose i *should* have observed, and the
    corrupted measurement disagrees.

    Needs N >= 4 (each fold must leave >= 3 pairs, `solve_hand_eye`'s minimum). Folds that
    fail to solve are recorded in ``failures`` and excluded from the statistics rather than
    raising, so one bad fold cannot hide the other N-1.

    NO verdict, NO threshold, NO accuracy claim: this returns measurements. What counts as
    an acceptable held-out residual on this rig is not yet known, and inventing a number
    here would freeze a guess into the pipeline.
    """
    if len(T_base_link6_list) != len(T_cam_marker_list):
        raise ValueError("T_base_link6_list and T_cam_marker_list must have the same length")
    n = len(T_base_link6_list)
    if n < 4:
        raise ValueError(
            f"leave-one-out needs >= 4 pose pairs (each fold leaves n-1 >= 3, solve_hand_eye's "
            f"minimum); got {n}"
        )
    if method not in _METHOD_FLAGS:
        raise ValueError(f"unknown method {method!r}; known: {sorted(_METHOD_FLAGS)}")

    T_full = solve_hand_eye(T_base_link6_list, T_cam_marker_list, methods=(method,))["per_method"][method]

    translation_residuals_mm: list[float | None] = [None] * n
    rotation_residuals_deg: list[float | None] = [None] * n
    x_shift_mm: list[float | None] = [None] * n
    x_shift_deg: list[float | None] = [None] * n
    failures: list[dict] = []

    for i in range(n):
        train = [j for j in range(n) if j != i]
        try:
            X_i = solve_hand_eye(
                [T_base_link6_list[j] for j in train],
                [T_cam_marker_list[j] for j in train],
                methods=(method,),
            )["per_method"][method]
        except Exception as exc:  # cv2 can raise on a degenerate fold
            failures.append({"index": i, "reason": f"{type(exc).__name__}: {exc}"})
            continue
        if not np.all(np.isfinite(X_i)):
            failures.append({"index": i, "reason": "solve returned non-finite values"})
            continue

        T_base_marker = _board_pose_estimate(T_base_link6_list, T_cam_marker_list, X_i, train)
        T_pred = (
            invert_transform(X_i)
            @ invert_transform(T_base_link6_list[i])
            @ T_base_marker
        )
        T_obs = T_cam_marker_list[i]

        dt = float(np.linalg.norm(T_pred[:3, 3] - T_obs[:3, 3]) * 1000.0)
        dr = _rotation_angle_deg(T_pred[:3, :3].T @ T_obs[:3, :3])
        if not (np.isfinite(dt) and np.isfinite(dr)):
            failures.append({"index": i, "reason": "prediction produced non-finite residuals"})
            continue

        translation_residuals_mm[i] = dt
        rotation_residuals_deg[i] = dr
        x_shift_mm[i] = float(np.linalg.norm(X_i[:3, 3] - T_full[:3, 3]) * 1000.0)
        x_shift_deg[i] = _rotation_angle_deg(X_i[:3, :3].T @ T_full[:3, :3])

    ok_idx = [i for i in range(n) if translation_residuals_mm[i] is not None]
    t_ok = [translation_residuals_mm[i] for i in ok_idx]
    r_ok = [rotation_residuals_deg[i] for i in ok_idx]

    def _stats(values):
        if not values:
            return {"mean": None, "median": None, "max": None}
        return {
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "max": float(np.max(values)),
        }

    t_stats, r_stats = _stats(t_ok), _stats(r_ok)
    # "Worst" is defined on TRANSLATION: it is the axis the acceptance spec is written in
    # (bias <= 2 cm/axis) and the one a mis-measured pose moves most directly. The rotation
    # column is reported per-pose so a rotation-only outlier is still visible.
    worst_pose_index = int(ok_idx[int(np.argmax(t_ok))]) if t_ok else None

    return {
        "method": method,
        "n_samples": n,
        "n_successful": len(ok_idx),
        "all_folds_succeeded": len(ok_idx) == n,
        "failures": failures,
        "translation_residuals_mm": translation_residuals_mm,
        "rotation_residuals_deg": rotation_residuals_deg,
        "x_shift_mm": x_shift_mm,
        "x_shift_deg": x_shift_deg,
        "mean_translation_mm": t_stats["mean"],
        "median_translation_mm": t_stats["median"],
        "max_translation_mm": t_stats["max"],
        "mean_rotation_deg": r_stats["mean"],
        "median_rotation_deg": r_stats["median"],
        "max_rotation_deg": r_stats["max"],
        "worst_pose_index": worst_pose_index,
    }
