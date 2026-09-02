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


# ===========================================================================
# Sphere scene rendering -- added 2026-08-30 for P3.
#
# The module above renders a PLANAR ArUco marker by homography, which is the right tool for
# the deployed estimator's own target but is the wrong shape for the P3 dataset: the sim
# target is the 25 mm red sphere (`dual_piper_vision_env_cfg.TARGET_MARKER_RADIUS`), and
# P2 cleanup §3 showed the two shapes sit at OPPOSITE ends of the depth-reduction error
# family (implied KAPPA 0.92 for the sphere, 0.00 for any planar front face). Testing a
# sphere label chain on a plane would exercise the easy case only.
#
# Analytic ray/sphere intersection, so `depth` is exact: no rasterisation, no z-buffer
# quantisation, no anti-aliasing. That is deliberate -- it makes the round-trip test measure
# the LABEL CHAIN (frames, conventions, reduction) rather than renderer noise. It is also the
# limitation: this path does NOT exercise Isaac's renderer, PhysX, shading, or the
# `distance_to_image_plane` annotator, so it cannot catch a defect that lives there.
# ===========================================================================

BACKGROUND_RGB: tuple[int, int, int] = (200, 200, 200)


@dataclass(frozen=True)
class Sphere:
    """A sphere in the OPTICAL frame: centre (3,) metres, radius metres, linear RGB colour."""

    centre_cam: np.ndarray
    radius_m: float
    color: tuple[float, float, float] = (1.0, 0.05, 0.05)  # == TARGET_MARKER_COLOR


@dataclass(frozen=True)
class SphereRender:
    """One rendered frame plus the two masks `visible_fraction` is the ratio of."""

    rgb: np.ndarray            # (H, W, 3) uint8
    depth: np.ndarray          # (H, W) float32 metres, distance_to_image_plane; NaN = no return
    target_mask: np.ndarray    # (H, W) bool -- target is the NEAREST surface at this pixel
    visible_fraction: float    # in-image unoccluded target pixels / full unoccluded footprint
    n_visible_px: int
    n_footprint_px: int        # the denominator, counted over an EXTENDED grid (see below)


def _sphere_depth_on_grid(
    sphere: Sphere, uu: np.ndarray, vv: np.ndarray, K: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Near-surface `distance_to_image_plane` and hit mask for one sphere over a pixel grid.

    `uu`/`vv` are pixel-CENTRE coordinates (`index + 0.5`), matching `geometry.project`'s
    convention. Ray direction is `((u-cx)/fx, (v-cy)/fy, 1)` -- unnormalised, so the ray
    parameter `t` IS the z coordinate, i.e. distance to the image PLANE and not ray length.
    Feeding ray length to `geometry.backproject` would inflate error with off-axis angle;
    the sweep names this as the single most likely silent bug in the whole study.
    """
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    dx = (uu - cx) / fx
    dy = (vv - cy) / fy
    dz = np.ones_like(dx)
    c = np.asarray(sphere.centre_cam, dtype=np.float64)
    r = float(sphere.radius_m)

    dd = dx * dx + dy * dy + dz * dz
    dc = dx * c[0] + dy * c[1] + dz * c[2]
    cc = float(c @ c) - r * r
    disc = dc * dc - dd * cc
    hit = disc > 0.0
    t = np.full(uu.shape, np.nan, dtype=np.float64)
    sq = np.sqrt(np.where(hit, disc, 0.0))
    t_near = (dc - sq) / dd
    hit &= t_near > 0.0
    t[hit] = t_near[hit]
    return t, hit


def _shade(sphere: Sphere, t: np.ndarray, hit: np.ndarray, uu, vv, K) -> np.ndarray:
    """Lambert shading with the light at the lens -- enough structure that the deployed red
    threshold (`r > max(g,b) + 10 and r > 60`) behaves as it does on the sim render."""
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    d = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1)
    p = d * t[..., None]
    n = p - np.asarray(sphere.centre_cam, dtype=np.float64)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    view = -d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-12)
    lam = np.clip(np.sum(n * view, axis=-1), 0.0, 1.0)
    shade = 0.35 + 0.65 * lam
    rgb = np.zeros(t.shape + (3,), dtype=np.float64)
    for i, ch in enumerate(sphere.color):
        rgb[..., i] = np.where(hit, np.clip(ch * shade, 0.0, 1.0) * 255.0, 0.0)
    return rgb


def render_sphere_view(
    target: Sphere,
    K: np.ndarray,
    image_size: tuple[int, int] = (112, 154),
    occluders: tuple[Sphere, ...] = (),
    background_rgb: tuple[int, int, int] = BACKGROUND_RGB,
    max_footprint_pad_px: int = 512,
) -> SphereRender:
    """Render `target` (and any `occluders`) analytically. `image_size` is (H, W).

    `visible_fraction` is contract §5.2 method (a), MASK COVERAGE: in-image pixels where the
    target is the nearest surface, divided by the pixel count the same pose would give with
    every occluder removed AND with no image boundary. The denominator is counted over a grid
    EXTENDED to the target's projected bounding box, which is what makes edge-of-frame
    clipping fall out of the same quantity as occlusion -- a target half outside the frame
    scores ~0.5 with no special case, and HIDDEN then covers "outside the frustum", "fully
    occluded" and "clipped away" through one mechanism.

    `depth` is NaN where no surface is hit, never 0.0: 0.0 is a legal depth reading in a
    clipped range and must not double as "no return".
    """
    H, W = int(image_size[0]), int(image_size[1])

    # --- in-image pass -----------------------------------------------------------------
    vv, uu = np.mgrid[0:H, 0:W]
    uu = uu + 0.5
    vv = vv + 0.5
    t_t, hit_t = _sphere_depth_on_grid(target, uu, vv, K)

    depth = np.where(hit_t, t_t, np.nan)
    rgb = np.zeros((H, W, 3), dtype=np.float64)
    rgb[:] = np.asarray(background_rgb, dtype=np.float64)
    shaded = _shade(target, t_t, hit_t, uu, vv, K)
    rgb[hit_t] = shaded[hit_t]
    nearest_is_target = hit_t.copy()

    for occ in occluders:
        t_o, hit_o = _sphere_depth_on_grid(occ, uu, vv, K)
        in_front = hit_o & (~hit_t | (t_o < t_t))
        if in_front.any():
            occ_rgb = _shade(occ, t_o, hit_o, uu, vv, K)
            rgb[in_front] = occ_rgb[in_front]
            depth = np.where(in_front, t_o, depth)
            nearest_is_target &= ~in_front

    # --- denominator: the target's FULL unoccluded footprint, image bounds ignored -------
    n_footprint = _footprint_px(target, K, H, W, max_footprint_pad_px)
    n_visible = int(nearest_is_target.sum())
    vf = float(n_visible / n_footprint) if n_footprint else 0.0

    return SphereRender(
        rgb=np.clip(rgb, 0, 255).astype(np.uint8),
        depth=depth.astype(np.float32),
        target_mask=nearest_is_target,
        visible_fraction=min(vf, 1.0),
        n_visible_px=n_visible,
        n_footprint_px=int(n_footprint),
    )


def _footprint_px(target: Sphere, K: np.ndarray, H: int, W: int, max_pad: int) -> int:
    """Unoccluded projected pixel count of `target`, counted past the image boundary.

    The grid is extended to the sphere's projected bounding box (its silhouette is a conic,
    so a box built from the centre projection plus the angular radius bounds it), capped at
    `max_pad` px so a near-degenerate pose cannot allocate an unbounded array.
    """
    c = np.asarray(target.centre_cam, dtype=np.float64)
    z = float(c[2])
    r = float(target.radius_m)
    if z <= r:  # centre at or behind the pupil, or the pupil inside the sphere
        return 0
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    u0, v0 = c[0] / z * fx + cx, c[1] / z * fy + cy
    # Angular radius -> a conservative pixel half-extent at the centre's depth.
    ru = fx * r / max(z - r, 1e-6)
    rv = fy * r / max(z - r, 1e-6)
    u_lo = int(np.floor(min(0.0, u0 - ru - 2)))
    u_hi = int(np.ceil(max(float(W), u0 + ru + 2)))
    v_lo = int(np.floor(min(0.0, v0 - rv - 2)))
    v_hi = int(np.ceil(max(float(H), v0 + rv + 2)))
    u_lo, v_lo = max(u_lo, -max_pad), max(v_lo, -max_pad)
    u_hi, v_hi = min(u_hi, W + max_pad), min(v_hi, H + max_pad)
    if u_hi <= u_lo or v_hi <= v_lo:
        return 0
    vv, uu = np.mgrid[v_lo:v_hi, u_lo:u_hi]
    _, hit = _sphere_depth_on_grid(target, uu + 0.5, vv + 0.5, K)
    return int(hit.sum())

#: Depth tolerance for "this surface is nearer than the target", `visible_fraction_from_depth`.
#: A rendered depth buffer carries quantisation (the pilot stores float16: ~1 mm at 1 m) and
#: sub-pixel disagreement between the analytic silhouette and the rasterised one at the rim,
#: so a strict `<` would score rim pixels as self-occluded. 10 mm is two orders below the
#: LD-1 occluder proximity (36-283 mm, STEP22 section 2.4); the pilot's regime assignment is
#: identical for every tolerance in 5-20 mm (STEP24 section 3).
DEPTH_OCCLUSION_TOL_M: float = 0.010


def visible_fraction_from_depth(
    target: Sphere,
    depth: np.ndarray,
    K: np.ndarray,
    tol_m: float = DEPTH_OCCLUSION_TOL_M,
    max_footprint_pad_px: int = 512,
) -> tuple[float, int, int]:
    """Contract section 5.2 method (a) against a RENDERED depth buffer. -> (vf, n_vis, n_footprint).

    Same rule as `render_sphere_view`: a pixel counts as target only where the target is hit
    AND no other surface is nearer, over the same `_sphere_depth_on_grid` silhouette and the
    same `_footprint_px` denominator. The one difference is where the occluders come from --
    here the whole `depth` buffer is the occluder source, so EVERY surface in the scene
    occludes, the robot's own links included.

    That is the LD-1 fix. `p3_isaac_replication` measured `vf` as a ratio of two renders with
    the robot present in BOTH, which cancels self-occlusion exactly: a target behind the arm
    with a visible rim scored `vf = 1.0` on 15 of the 5,000 pilot frames (STEP22 section 2.4),
    and a confidence head trained on that label learns to claim range through the arm
    (STEP23 section 5). One occlusion test, two occluder sources, is the fix.

    `depth` is `distance_to_image_plane` in metres, NaN or non-positive where there is no
    return; a pixel with no return cannot occlude. Nothing else about the label contract
    changes -- frame, units, target size and the CLEAR/PARTIAL/HIDDEN thresholds on `vf` are
    all untouched.
    """
    H, W = int(depth.shape[0]), int(depth.shape[1])
    vv, uu = np.mgrid[0:H, 0:W]
    t_t, hit_t = _sphere_depth_on_grid(target, uu + 0.5, vv + 0.5, K)

    other = np.asarray(depth, dtype=np.float64)
    returned = np.isfinite(other) & (other > 0.0)
    nearer = returned & ((t_t - other) > tol_m)
    n_visible = int((hit_t & ~nearer).sum())

    n_footprint = _footprint_px(target, K, H, W, max_footprint_pad_px)
    vf = float(n_visible / n_footprint) if n_footprint else 0.0
    return min(vf, 1.0), n_visible, int(n_footprint)
