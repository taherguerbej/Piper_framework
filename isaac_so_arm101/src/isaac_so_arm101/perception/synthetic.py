"""Synthetic image/depth rendering, for testing the perception stack without hardware.

Renders a single ArUco marker as seen from a known `T_cam_marker` pose, using
a planar homography (exact for a pinhole camera + planar target) plus an
analytic ray/plane-intersection depth map over the marker's footprint.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import geometry
from .detector import DEFAULT_DICTIONARY

BACKGROUND_GRAY = 200
MARKER_BITMAP_PX = 600
QUIET_ZONE_FRAC = 0.25  # white border width, as a fraction of the marker bitmap size


def render_marker_view(
    T_cam_marker: np.ndarray,
    K: np.ndarray,
    marker_size_m: float,
    image_size: tuple[int, int] = (480, 640),
    marker_id: int = 0,
    dictionary: int = DEFAULT_DICTIONARY,
) -> tuple[np.ndarray, np.ndarray]:
    """Render a synthetic (rgb, depth) pair for a marker at `T_cam_marker`.

    `image_size` is (H, W). `depth` is float32 meters, 0.0 where invalid
    (outside the marker's projected footprint — this synthetic scene has no
    other geometry).
    """
    H, W = image_size
    dictionary_obj = cv2.aruco.getPredefinedDictionary(dictionary)
    marker_bitmap = cv2.aruco.generateImageMarker(dictionary_obj, marker_id, MARKER_BITMAP_PX)
    marker_bitmap_bgr = cv2.cvtColor(marker_bitmap, cv2.COLOR_GRAY2BGR)

    # White quiet zone around the marker: real ArUco detection relies on a clean
    # white margin for reliable adaptive thresholding, and its absence was making
    # PnP noticeably noisier (occasional multi-mm outliers) at typical camera
    # distances/tilts. Pad the bitmap and warp the whole padded plane through the
    # SAME homography fit from the marker's own four corners: a homography valid
    # for one set of coplanar points is valid for the whole plane, so this places
    # the border in its true projected position for free.
    m = MARKER_BITMAP_PX
    border_px = int(round(m * QUIET_ZONE_FRAC))
    padded = cv2.copyMakeBorder(
        marker_bitmap_bgr, border_px, border_px, border_px, border_px, cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )
    padded_m = m + 2 * border_px

    half = marker_size_m / 2.0
    obj_corners = np.array(
        [[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0]],
        dtype=np.float64,
    )
    rvec, _ = cv2.Rodrigues(T_cam_marker[:3, :3])
    tvec = T_cam_marker[:3, 3].reshape(3, 1)
    dist = np.zeros(5)
    img_corners, _ = cv2.projectPoints(obj_corners, rvec, tvec, K, dist)
    img_corners = img_corners.reshape(4, 2).astype(np.float32)

    # source corners of the (unpadded) marker square, in the padded bitmap's pixel space.
    src_corners = np.array(
        [
            [border_px, border_px],
            [border_px + m - 1, border_px],
            [border_px + m - 1, border_px + m - 1],
            [border_px, border_px + m - 1],
        ],
        dtype=np.float32,
    )
    homography = cv2.getPerspectiveTransform(src_corners, img_corners)

    rgb = np.full((H, W, 3), BACKGROUND_GRAY, dtype=np.uint8)
    warped = cv2.warpPerspective(padded, homography, (W, H), borderValue=(BACKGROUND_GRAY,) * 3)
    mask = cv2.warpPerspective(
        np.full((padded_m, padded_m), 255, dtype=np.uint8), homography, (W, H), borderValue=0
    )
    rgb[mask > 0] = warped[mask > 0]

    depth = _analytic_plane_depth(mask, T_cam_marker, K)
    return rgb, depth


def _analytic_plane_depth(mask: np.ndarray, T_cam_marker: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Ray/plane intersection depth (meters) over `mask`'s nonzero pixels, 0 elsewhere."""
    H, W = mask.shape
    depth = np.zeros((H, W), dtype=np.float32)
    vs, us = np.nonzero(mask)
    if len(us) == 0:
        return depth

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    dirs = np.stack(
        [(us.astype(np.float64) - cx) / fx, (vs.astype(np.float64) - cy) / fy, np.ones_like(us, dtype=np.float64)],
        axis=1,
    )  # (N, 3), z-component == 1

    normal = T_cam_marker[:3, 2]  # marker plane normal, camera/optical frame
    p0 = T_cam_marker[:3, 3]  # a point on the plane (marker origin), camera/optical frame
    denom = dirs @ normal
    valid = np.abs(denom) > 1e-9
    t = np.full(len(us), np.nan)
    t[valid] = (p0 @ normal) / denom[valid]

    depth_vals = t  # dirs[:, 2] == 1, so plane-hit depth == t
    ok = valid & (depth_vals > 0) & np.isfinite(depth_vals)
    depth[vs[ok], us[ok]] = depth_vals[ok].astype(np.float32)
    return depth


@dataclass
class PoseSample:
    T_cam_marker: np.ndarray


def _projected_corners(T_cam_marker: np.ndarray, marker_size_m: float, K: np.ndarray) -> np.ndarray:
    half = marker_size_m / 2.0
    obj_corners = np.array(
        [[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0]],
        dtype=np.float64,
    )
    corners_optical = geometry.transform_point(T_cam_marker, obj_corners)  # (4, 3)
    z = corners_optical[:, 2]
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    u = corners_optical[:, 0] / z * fx + cx
    v = corners_optical[:, 1] / z * fy + cy
    return np.stack([u, v], axis=1), z


def sample_camera_marker_pose(
    rng: np.random.Generator,
    marker_size_m: float,
    K: np.ndarray,
    image_size: tuple[int, int] = (480, 640),
    min_dist_m: float = 0.3,
    max_dist_m: float = 1.2,
    min_tilt_deg: float = 8.0,
    max_tilt_deg: float = 35.0,
    frame_margin_px: float = 10.0,
    max_attempts: int = 200,
) -> np.ndarray:
    """Random `T_cam_marker` with the marker fully inside the frame and roughly facing the camera.

    `min_tilt_deg` keeps the marker away from the perfectly-centered,
    perfectly-fronto-parallel pose: that configuration is a genuine
    singularity of planar (IPPE) pose estimation — both the correct pose and
    its 180 deg-about-the-optical-axis mirror reproject identically — so real
    calibration/bench protocols avoid it by construction, not just by luck.

    "Fully in frame" is checked against the actual perspective-projected
    corners (rejection sampling), not a closed-form footprint estimate — at
    high tilt the projected quad can be noticeably larger/skewed than a
    naive `marker_size * f / Z` bound predicts, which under-margins the
    placement and clips the marker off the edge of the frame.
    """
    H, W = image_size

    for _ in range(max_attempts):
        Z = rng.uniform(min_dist_m, max_dist_m)
        # coarse footprint estimate just to pick a plausible off-center range to sample from;
        # the actual accept/reject check below uses the real projected corners.
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        half_footprint_px = 0.5 * marker_size_m * max(fx, fy) / Z
        margin_px = half_footprint_px + frame_margin_px
        max_off_x = max(0.0, min(cx, W - cx) - margin_px)
        max_off_y = max(0.0, min(cy, H - cy) - margin_px)
        off_x_px = rng.uniform(-max_off_x, max_off_x)
        off_y_px = rng.uniform(-max_off_y, max_off_y)
        X = off_x_px / fx * Z
        Y = off_y_px / fy * Z
        t = np.array([X, Y, Z])

        # Base rotation: marker frontal to the camera (marker +Z axis -> -camera +Z axis).
        R0 = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
        tilt = np.radians(rng.uniform(min_tilt_deg, max_tilt_deg))
        tilt_axis_angle = rng.uniform(0.0, 2 * np.pi)
        tilt_axis = np.array([np.cos(tilt_axis_angle), np.sin(tilt_axis_angle), 0.0])
        spin = rng.uniform(0.0, 2 * np.pi)

        R_tilt = geometry.axis_angle_to_matrix(tilt_axis, tilt)
        R_spin = geometry.axis_angle_to_matrix(np.array([0.0, 0.0, 1.0]), spin)
        R = R_tilt @ R0 @ R_spin

        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t

        corners_px, corners_z = _projected_corners(T, marker_size_m, K)
        if np.any(corners_z <= 0.0):
            continue
        if (
            np.all(corners_px[:, 0] >= frame_margin_px)
            and np.all(corners_px[:, 0] <= W - frame_margin_px)
            and np.all(corners_px[:, 1] >= frame_margin_px)
            and np.all(corners_px[:, 1] <= H - frame_margin_px)
        ):
            return T

    raise RuntimeError(
        f"sample_camera_marker_pose: failed to find an in-frame pose in {max_attempts} attempts "
        f"(marker_size_m={marker_size_m}, image_size={image_size}, dist=[{min_dist_m}, {max_dist_m}])"
    )
