"""Frame conventions, transform helpers, and the fixed camera-mount offset.

Conventions (fixed for this whole package, referenced everywhere else):

- Optical frame: ROS "optical" convention — +Z forward (out of the lens, into
  the scene), +X right, +Y down. This is the frame `backproject()` returns
  points in, and the frame ArUco/PnP poses (`T_cam_marker`) are expressed in.
- Quaternions: always (w, x, y, z) — "wxyz", matching IsaacLab's convention.
- Base frame: the LEFT Piper arm's own base (URDF link `left_base_link`),
  same as the sim env's FK root. This is the frame `estimator.py` reports
  target positions in.
- Homogeneous transforms `T_a_b` map points/frames expressed in `b` into `a`:
  `p_a = T_a_b @ [p_b; 1]`. Composition follows matrix order:
  `T_a_c = T_a_b @ T_b_c`.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Fixed left_link6 -> ZED left-optical-frame offset.
#
# Authoritative source: isaac_so_arm101.training.dual_piper_teacher_env_cfg
# .ZED_OPTICAL_OFFSET_POS / .ZED_OPTICAL_OFFSET_QUAT (applied to body_name=
# "left_link6" by `_optical_frame_world_pose`). That is what the trained
# dual_piper_reach_est_v3 policy's simulated-perception term actually uses,
# so it is authoritative here too, NOT the dual_piper.urdf camera-mount chain
# (which composes to a visibly different pose - see NOTE below).
#
# test_geometry.py parses ZED_OPTICAL_OFFSET_POS/QUAT out of that training
# file with `ast` (no isaaclab import) and asserts equality with the two
# constants below, so drift between the two files fails CI instead of
# silently diverging.
#
# NOTE (discrepancy found while wiring this up): the CC_Prompt spec's nominal
# value for the position was (+0.08374, 0.00111, 0.035) - positive X. The
# repo's actual training constant has NEGATIVE X: (-0.08374, 0.00111, 0.035).
# Repo wins (per the prompt's own tie-break rule); used below.
#
# Separately: composing the dual_piper.urdf fixed-joint chain from left_link6
# through left_zed_mount_joint -> left_zed_camera_center_joint ->
# left_zed_left_camera_joint -> left_zed_left_camera_joint_optical gives
# pos=(-0.0795, 0.0054, 0.061), i.e. ~4-5 mm off in X/Y and ~26 mm off in Z
# from the training constant below, with a different rotation entirely (the
# URDF chain includes the optical-axis-swap rotation; the training constant
# does not - it looks like a single analytic yaw-only approximation, not the
# full physical mount chain). The two were never meant to be bit-identical,
# but the ~2.6 cm Z gap is worth a hardware sanity check once the real ZED
# mount is measured.
# ---------------------------------------------------------------------------

LEFT_LINK6_TO_OPTICAL_POS: tuple[float, float, float] = (-0.08374, 0.00111, 0.035)
LEFT_LINK6_TO_OPTICAL_QUAT_WXYZ: tuple[float, float, float, float] = (0.92388, 0.0, 0.0, -0.38268)


# ---------------------------------------------------------------------------
# Rotation helpers.
# ---------------------------------------------------------------------------


def rpy_to_matrix(rpy: np.ndarray | tuple[float, float, float]) -> np.ndarray:
    """URDF-convention fixed-axis roll/pitch/yaw -> 3x3 rotation matrix (R = Rz @ Ry @ Rx)."""
    r, p, y = (float(v) for v in rpy)
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def axis_angle_to_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues' formula: unit rotation `axis` + `angle` (rad) -> 3x3 rotation matrix."""
    axis = np.asarray(axis, dtype=np.float64)
    norm = np.linalg.norm(axis)
    if norm < 1e-12:
        return np.eye(3)
    axis = axis / norm
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def matrix_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix -> (w, x, y, z) quaternion."""
    tr = np.trace(R)
    if tr > 0:
        S = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * S
        x = (R[2, 1] - R[1, 2]) / S
        y = (R[0, 2] - R[2, 0]) / S
        z = (R[1, 0] - R[0, 1]) / S
    else:
        i = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]]))
        if i == 0:
            S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            w = (R[2, 1] - R[1, 2]) / S
            x = 0.25 * S
            y = (R[0, 1] + R[1, 0]) / S
            z = (R[0, 2] + R[2, 0]) / S
        elif i == 1:
            S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
            w = (R[0, 2] - R[2, 0]) / S
            x = (R[0, 1] + R[1, 0]) / S
            y = 0.25 * S
            z = (R[1, 2] + R[2, 1]) / S
        else:
            S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
            w = (R[1, 0] - R[0, 1]) / S
            x = (R[0, 2] + R[2, 0]) / S
            y = (R[1, 2] + R[2, 1]) / S
            z = 0.25 * S
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def quat_wxyz_to_matrix(q: np.ndarray | tuple[float, float, float, float]) -> np.ndarray:
    """(w, x, y, z) quaternion -> 3x3 rotation matrix."""
    w, x, y, z = (float(v) for v in q)
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


# ---------------------------------------------------------------------------
# Homogeneous transform helpers.
# ---------------------------------------------------------------------------


def pose_to_matrix(
    pos: np.ndarray | tuple[float, float, float],
    quat_wxyz: np.ndarray | tuple[float, float, float, float],
) -> np.ndarray:
    """(pos, quat_wxyz) -> 4x4 homogeneous transform."""
    T = np.eye(4)
    T[:3, :3] = quat_wxyz_to_matrix(quat_wxyz)
    T[:3, 3] = pos
    return T


def matrix_to_pose(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """4x4 homogeneous transform -> (pos (3,), quat_wxyz (4,))."""
    return T[:3, 3].copy(), matrix_to_quat_wxyz(T[:3, :3])


def invert_transform(T: np.ndarray) -> np.ndarray:
    """Inverse of a 4x4 rigid transform (uses R.T, not a generic matrix inverse)."""
    R = T[:3, :3]
    t = T[:3, 3]
    Tinv = np.eye(4)
    Tinv[:3, :3] = R.T
    Tinv[:3, 3] = -R.T @ t
    return Tinv


def compose_transforms(*transforms: np.ndarray) -> np.ndarray:
    """Chain 4x4 transforms left to right: compose_transforms(T_a_b, T_b_c, T_c_d) == T_a_d."""
    T = np.eye(4)
    for Ti in transforms:
        T = T @ Ti
    return T


def transform_point(T: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Apply a 4x4 transform to a (3,) point or (N, 3) array of points."""
    point = np.asarray(point, dtype=np.float64)
    if point.ndim == 1:
        return (T[:3, :3] @ point) + T[:3, 3]
    return point @ T[:3, :3].T + T[:3, 3]


def T_link6_optical() -> np.ndarray:
    """Fixed 4x4 transform mapping the ZED left-optical frame into `left_link6`."""
    return pose_to_matrix(LEFT_LINK6_TO_OPTICAL_POS, LEFT_LINK6_TO_OPTICAL_QUAT_WXYZ)


# ---------------------------------------------------------------------------
# Pixel <-> optical-frame geometry.
# ---------------------------------------------------------------------------


def backproject(uv: tuple[float, float], depth_m: float, K: np.ndarray) -> np.ndarray:
    """Pinhole back-projection: pixel (u, v) + depth (m) -> (3,) point in the optical frame."""
    u, v = uv
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    x = (u - cx) / fx * depth_m
    y = (v - cy) / fy * depth_m
    return np.array([x, y, depth_m], dtype=np.float64)
