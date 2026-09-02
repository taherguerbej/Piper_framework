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

import math

import numpy as np

# ---------------------------------------------------------------------------
# Fixed left_link6 -> ZED left-optical-frame offset.
#
# Authoritative source: isaac_so_arm101.training.dual_piper_teacher_env_cfg
# .ZED_OPTICAL_OFFSET_POS / .ZED_OPTICAL_OFFSET_QUAT (applied to body_name=
# "left_link6" by `_optical_frame_world_pose`). That is what the trained
# dual_piper_reach_est_v3 policy's simulated-perception term actually uses.
#
# As of 2026-08-14 the dual_piper.urdf camera-mount chain agrees with it, so
# there is no longer a second candidate: composing left_link6 through
# left_zed_mount_joint -> left_zed_camera_center_joint ->
# left_zed_left_camera_joint -> left_zed_left_camera_joint_optical reproduces
# the two constants below to 0.0026 mm and 0.00035 deg. (That residue is
# rounding: the URDF writes 0.7854 for pi/4, and the constants are stored to
# 5 dp - the stored quaternion's norm is 0.999999118, not 1.)
#
# test_geometry.py parses ZED_OPTICAL_OFFSET_POS/QUAT out of that training
# file with `ast` (no isaaclab import) and asserts equality with the two
# constants below, so drift between the two files fails CI instead of
# silently diverging. Nothing yet guards either against the URDF - which is
# precisely how the mismatch described below survived for months.
#
# NOTE (discrepancy found while wiring this up): the CC_Prompt spec's nominal
# value for the position was (+0.08374, 0.00111, 0.035) - positive X. The
# repo's actual training constant has NEGATIVE X: (-0.08374, 0.00111, 0.035).
# Repo wins (per the prompt's own tie-break rule); used below.
#
# HISTORY: until 2026-08-14 the URDF chain composed to pos (-0.0795, 0.0054,
# 0.061) with a rotation 90.00 deg away from the constant below, and this
# comment recorded the gap as "worth a hardware sanity check". The cause was a
# missing -90 deg pitch on `left_zed_mount_joint`, which aimed the lens
# sideways past the gripper instead of along the approach axis. The pitch was
# identified and documented in HANDOFF_phase2_zed_renderer.md but never written
# to any URDF; it was applied 2026-08-14 after the sideways aim was confirmed
# live in the Isaac Sim GUI. The constants below did not change and never were
# the problem.
#
# The hardware sanity check is still owed: scripts/hw/collect_handeye.py solves
# AX=XB for T_link6_cam on the real rig and has never been run. Until it has,
# both files agree with each other but neither is confirmed against the ZED as
# physically bolted on.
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


def centre_from_surface_depth(
    uv: tuple[float, float],
    z_surface_m: float,
    K: np.ndarray,
    radius_m: float,
    *,
    offset: str = "ray",
) -> np.ndarray:
    """Near-surface depth at the target's centroid pixel -> the target CENTRE (STAGE0 section 4.3).

    `z_surface_m` is `distance_to_image_plane` at (u, v) -- what any depth reduction over the
    centroid neighbourhood returns. For a sphere the ray through the centre meets the surface
    at `centre - r * dir`, so the centre is `surface + r * dir` ALONG THE RAY (section 4.3
    prose, line 368; `baseline_estimate.recover_point_cam`), i.e.
    `z_centre = z_surface + r * cos(theta)`. This is the ONE canonical implementation; the
    training head's torch copy is asserted equal to it.

    `offset="z"` is section 4.3's FORMULA (`+ r` on z), kept ONLY as a negative control for
    `tests/test_geometric_route.py`: it is wrong by `r (1/cos(theta) - 1)` -- 3.0 mm median
    at the pilot's bearings (HANDOFF_STEP20 section 2) -- and fails line 368's own < 1 mm
    synthetic-sphere test above ~16 deg. Never use it for an estimate.
    """
    u, v = float(uv[0]), float(uv[1])
    if offset == "z":
        return backproject((u, v), float(z_surface_m) + float(radius_m), K)
    if offset != "ray":
        raise ValueError(f"offset must be 'ray' or 'z', got {offset!r}")
    xn = (u - K[0, 2]) / K[0, 0]
    yn = (v - K[1, 2]) / K[1, 1]
    cos_theta = 1.0 / math.sqrt(1.0 + xn * xn + yn * yn)
    return backproject((u, v), float(z_surface_m) + float(radius_m) * cos_theta, K)


def project(point_cam: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Pinhole projection: (3,) or (N, 3) optical-frame point -> (2,) or (N, 2) pixel (u, v).

    The exact inverse of `backproject` for `z > 0`: `backproject(project(p, K), p[2], K) == p`.
    Added 2026-08-30 for P3 so the dataset labeller and every consumer share ONE projection,
    rather than each re-writing `u = fx*x/z + cx` (the pattern that produced the half-pixel
    centroid defect P2 had to fix in four places).

    PIXEL-CENTRE CONVENTION: with `cx = W/2`, pixel `i` spans `[i, i+1)` and its CENTRE is at
    `i + 0.5`. The `(u, v)` returned here is therefore in centre-convention units, and any
    centroid built from `np.nonzero`/`cv2` integer indices must have `+0.5` added before it is
    compared with this output. See HANDOFF_P2_closeout_2026-08-30.md §1.

    Points at or behind the pupil (`z <= 0`) have no projection; they return NaN rather than
    the mirrored point a bare division produces, which would otherwise land inside the image
    and read as visible.
    """
    p = np.asarray(point_cam, dtype=np.float64)
    single = p.ndim == 1
    p = np.atleast_2d(p)
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    z = p[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.where(z > 0.0, p[:, 0] / z * fx + cx, np.nan)
        v = np.where(z > 0.0, p[:, 1] / z * fy + cy, np.nan)
    uv = np.stack([u, v], axis=1)
    return uv[0] if single else uv


def intrinsics_from_half_fov(width: int, height: int, half_fov_deg: float) -> np.ndarray:
    """3x3 pinhole `K` for a square-pixel camera with a given HORIZONTAL half-FOV.

    `fx = fy = (W/2) / tan(half_fov)`, `cx, cy = W/2, H/2` -- the same construction the sim
    camera arrives at by solving `focal_length` from `half_fov_deg` and the horizontal
    aperture (`training/dual_piper_vision_env_cfg.py`), expressed directly in pixels so it
    needs no aperture and no `isaaclab` import. The vertical half-FOV is then DERIVED,
    `atan((H/2)/fx)`, and is NOT equal to the horizontal one for a non-square image.
    """
    fx = (0.5 * float(width)) / np.tan(np.radians(float(half_fov_deg)))
    return np.array(
        [[fx, 0.0, 0.5 * float(width)], [0.0, fx, 0.5 * float(height)], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
