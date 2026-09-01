"""Quantitative wrist-camera check in sim: sphere layout, pixel reprojection, depth.

Section 6.1. The 2026-08-14 mount fix was confirmed *by eye* in the Isaac Sim GUI
(``live_camera_view.py``) and nothing about it has been checked numerically. This
script does that: it spreads coloured spheres across the field of view at known
optical-frame coordinates, renders one frame through an ``isaaclab.sensors.Camera``
bolted to ``left_link6``, and compares

  1. where each sphere is PREDICTED to land (pinhole projection through the
     intrinsics the sensor itself reports) against where it ACTUALLY rendered
     (colour-mask centroid), and
  2. the depth buffer at that pixel against the sphere's known optical-frame Z.

It also proves the sphere placed BEHIND the lens contributes nothing to the frame,
and identifies the white angular shape that appeared in the lower right of the
previous session's wrist view.

    .venv/bin/python -u scripts/analysis/sim_camera_verification.py --self_test
    .venv/bin/python -u scripts/analysis/sim_camera_verification.py

Nothing here writes to the robot, the training configs, ``perception/geometry.py``,
or ``ZED_OPTICAL_OFFSET_POS/QUAT``. It reads ``DUAL_PIPER_CFG`` and writes only into
``--out_dir`` and ``--report``.

Which mount is loaded
---------------------
``--mount urdf`` (the default) is what ``dual_piper.urdf``'s fixed-joint chain
composes to as the file stands on disk, after the 2026-08-14 pitch fix:

    left_zed_mount_joint  rpy="0 -1.5708 0.7854"  xyz="-0.03 -0.03 0.045"
      -> left_zed_camera_center_joint -> left_zed_left_camera_joint
      -> left_zed_left_camera_joint_optical
      =  pos (-0.08374, 0.001113, 0.035)  quat (0.92388, 0, 0, -0.382683)

whose view axis is 0.00 deg from ``link6 +Z``, the gripper approach axis. That is
also ``ZED_OPTICAL_OFFSET_POS/QUAT`` to 0.0026 mm / 0.00035 deg.

``--mount preflip`` is the pre-fix chain (``rpy="0 0 0.7854"``, no pitch), which
composes to pos (-0.079498, 0.005355, 0.061), quat (0.653282, -0.653282, 0.270597,
-0.270597) and aims the lens 90.00 deg AWAY from the approach axis. It is kept only
so the regression stays reproducible. Every sphere below is placed in the *camera's*
optical frame, so under ``preflip`` the spheres still land in frame -- what changes
is where the frame points at the world, i.e. which parts of the robot occlude them.

Camera parameters
-----------------
Taken from the ZED work already in this repo rather than invented here:
``focal_length = 7.34`` cm and ``horizontal_aperture = 20.955`` are the values in
``docs/camera_integration.md`` sec.3, ``zed_live_isaac.py`` and ``test_zed_camera.py``;
they give a 54.99 deg horizontal half-FOV, which is the same cone as the training
reward's ``half_fov_deg = 55.0``. ``clipping_range = (0.05, 5.0)`` is likewise the
ZED-matched range from those scripts (training uses the looser (0.01, 20.0)).

Two deliberate departures from ``docs/camera_integration.md``:

* it documents ``data_types=["rgb", "distance_to_camera"]``; this script requests
  ``distance_to_image_plane``, i.e. perpendicular Z rather than radial range. That
  is what ``perception.geometry.backproject`` expects, what the real ZED publishes
  on ``depth_registered``, and what ``dual_piper_vision_env_cfg`` uses. Comparing a
  radial range against an optical-frame Z would build in a systematic error.
* ``vertical_aperture`` is set EXPLICITLY to ``horizontal_aperture * height/width``.
  ``HANDOFF_wrist_cam_render_2026-08-13.md`` sec.5 recorded a projection/renderer
  disagreement at the top edge of a 320x240 frame and suspected exactly this: Kit
  conforms the vertical aperture to the render aspect while ``Camera`` reports
  ``f_y = f_x`` unconditionally. Pinning it makes the pixels square by construction,
  and CHECK 2 below verifies the reported ``f_y`` against the aperture actually
  authored on the prim instead of trusting it.

No measured ``camera_info`` K from the physical ZED is recorded anywhere in this
repo -- the hardware path reads it live off ``/zed/zed_node/rgb/camera_info``, and
``collect_handeye.py``'s ``K = [[700,0,480],[0,700,270]]`` at 960x540 is a synthetic
dry-run value, not a measurement. So the sim FOV cannot be reconciled against the
real lens yet; that is hand-eye work (6.3), not this script.

Traps this works around
-----------------------
1. The ZED housing box (``dual_piper.urdf`` ``left_zed_camera_center``) puts the
   left-lens frame 25 mm INSIDE itself and filled 44.7% of the 2026-08-13 frame at a
   constant 0.0250 m. Its ``/visuals`` Xform is made invisible before ``sim.reset()``.
   ``/collisions`` prims are never touched, so physics stays bit-identical.
2. Robot meshes live inside instanceable references, so ``stage.Traverse()`` cannot
   descend into them. Visibility is therefore toggled on the ``.../visuals`` Xform,
   whose invisibility the instance proxies inherit.
3. The USD prim transform of a link inside a GPU-physics articulation is authored at
   the asset's all-zero joint pose and never written back. Sphere world positions are
   composed from the LIVE camera pose the sensor reports (``Camera.data.pos_w`` /
   ``quat_w_ros``, which come off the physics view), cross-checked against a PhysX
   composition of ``left_link6`` x the mount offset. CHECK 1 prints both.
4. ``UrdfFileCfg`` caches its URDF->USD conversion under ``/tmp/IsaacLab/usd_*``. The
   mount rpy changed on 2026-08-14; if the arm geometry looks pre-fix, clear it.

A note on what CHECK 4's depth tolerance is applied to
------------------------------------------------------
The depth buffer at a sphere's centroid pixel reports the range to the sphere's
FRONT SURFACE, not to its centre. For a sphere of radius r whose centre sits at
optical-frame C with |C| = D, the ray through the projected centre first hits the
surface at ``z_expected = C_z * (1 - r/D)``. At r = 0.03 m and D = 0.40 m that is
3.0 cm shallower than C_z -- three times the 1 cm gate, for a perfectly correct
renderer. So both numbers are reported per sphere, and the gate is applied to
``dz_surface = z_measured - z_expected``. ``dz_centre = z_measured - C_z`` is
printed alongside and should come out at very nearly -r.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import traceback

import cv2
import numpy as np

from isaaclab.app import AppLauncher

# ---------------------------------------------------------------------------
# Constants.
#
# Written out as literals. This script imports nothing from the training package
# except the robot asset, so it can neither perturb nor be perturbed by
# ZED_OPTICAL_OFFSET_POS/QUAT or any env cfg.
# ---------------------------------------------------------------------------

ENV_NS = "/World/envs/env_0"
ROBOT_PATH = f"{ENV_NS}/Robot"
LINK6_PATH = f"{ROBOT_PATH}/left_link6"
CAMERA_PATH = f"{LINK6_PATH}/wrist_cam"
HOUSING_LINK = "left_zed_camera_center"

# Candidate T_link6_optical transforms; quats are wxyz in the ROS optical
# convention (+Z forward out of the lens, +X image-right, +Y image-down).
# See the module docstring for how each was derived and which is real.
MOUNTS = {
    "urdf": ((-0.08374, 0.001113, 0.035), (0.92388, 0.0, 0.0, -0.382683)),
    "preflip": ((-0.079498, 0.005355, 0.061), (0.653282, -0.653282, 0.270597, -0.270597)),
}

SPHERE_RADIUS = 0.03
PARKED_POS = (0.0, 0.0, -50.0)  # where a sphere goes to be provably out of the scene

# (key, label, rgb, position in the OPTICAL frame: +Z forward, +X right, +Y down)
# Spread across the FOV on purpose: the 2026-08-14 GUI scene stacked three of them
# on the optical axis, where they project to one pixel and occlude each other.
SPHERES = [
    ("S1", "red", (1.0, 0.0, 0.0), (0.00, 0.00, 0.40)),
    ("S2", "green", (0.0, 1.0, 0.0), (0.15, -0.12, 0.60)),
    ("S3", "blue", (0.0, 0.0, 1.0), (-0.15, -0.12, 0.80)),
    ("S4", "yellow", (1.0, 1.0, 0.0), (0.30, 0.12, 0.60)),
    ("S5", "magenta", (1.0, 0.0, 1.0), (-0.30, 0.12, 0.60)),
    ("S6", "white", (1.0, 1.0, 1.0), (0.00, 0.00, -0.40)),  # BEHIND: must NOT appear
]
BEHIND_KEY = "S6"
VISIBLE_SPHERES = [s for s in SPHERES if s[0] != BEHIND_KEY]

# Link groups for the occluder experiment (CHECK 6).
RIGHT_ARM_LINKS = (
    "right_base_link", "right_link1", "right_link2", "right_link3",
    "right_link4", "right_link5", "right_link6", "right_gripper_base",
    "right_link7", "right_link8",
)
LEFT_GRIPPER_LINKS = ("left_gripper_base", "left_link7", "left_link8")


# ---------------------------------------------------------------------------
# Pure functions: no isaaclab, no sim. Exercised by --self_test.
# ---------------------------------------------------------------------------

# OpenCV hue (0-179) of each reference colour, and the gates that separate a
# saturated coloured sphere from the scene's greys. Hue is used rather than raw
# RGB thresholds because it is invariant to how dimly the dome light happens to
# illuminate the sphere -- the 2026-08-13 run measured saturated spheres reading
# as low as 106/255, which a fixed "> 120" threshold would have missed entirely.
HUE_OF = {"red": 0, "yellow": 30, "green": 60, "blue": 120, "magenta": 150}
SAT_MIN = 90  # /255
VAL_MIN = 30  # /255
HUE_TOL = 12  # OpenCV units, i.e. +/- 24 degrees
WHITE_SAT_MAX = 40
WHITE_VAL_MIN = 190


def project(p_opt: np.ndarray, K: np.ndarray) -> tuple[float, float]:
    """Pinhole projection of an optical-frame point: u = fx*x/z + cx, v = fy*y/z + cy."""
    x, y, z = (float(v) for v in p_opt)
    return float(K[0, 0] * x / z + K[0, 2]), float(K[1, 1] * y / z + K[1, 2])


def expected_surface_z(p_opt: np.ndarray, radius: float) -> float:
    """Optical-frame Z the depth buffer should report at a sphere's centroid pixel.

    The ray through the projected centre meets the sphere's front surface at
    distance ``D - r`` from the lens, where ``D = |C|``. That point is ``C*(D-r)/D``,
    whose Z component is ``C_z * (1 - r/D)``. See the module docstring.
    """
    p = np.asarray(p_opt, dtype=np.float64)
    D = float(np.linalg.norm(p))
    return float(p[2] * (1.0 - radius / D))


def colour_mask(rgb: np.ndarray, label: str) -> np.ndarray:
    """Boolean mask of pixels belonging to the named sphere colour.

    ``rgb`` is HxWx3 uint8. ``label`` is a key of ``HUE_OF``, or "white" for the
    low-saturation / high-value case (the behind-camera sphere).
    """
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb[..., :3]), cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0].astype(np.int16), hsv[..., 1], hsv[..., 2]
    if label == "white":
        return (s <= WHITE_SAT_MAX) & (v >= WHITE_VAL_MIN)
    ref = HUE_OF[label]
    # Circular hue distance, so red (which straddles 0/180) is not cut in half.
    dh = np.abs(h - ref)
    dh = np.minimum(dh, 180 - dh)
    return (dh <= HUE_TOL) & (s >= SAT_MIN) & (v >= VAL_MIN)


def largest_blob(mask: np.ndarray) -> dict:
    """Largest 8-connected component of a boolean mask.

    Returns ``{"found", "area", "n_blobs", "centroid_uv", "bbox"}``. ``centroid_uv``
    is ``(u, v)`` in pixels with the OpenCV centre-of-mass convention. ``n_blobs`` is
    reported so a mask that has been polluted by something else in the scene shows
    up as a number rather than silently shifting the centroid.
    """
    m = np.ascontiguousarray(mask.astype(np.uint8))
    n_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(m, connectivity=8)
    # label 0 is background
    if n_labels <= 1:
        return {"found": False, "area": 0, "n_blobs": 0, "centroid_uv": (float("nan"),) * 2,
                "bbox": (0, 0, 0, 0)}
    areas = stats[1:, cv2.CC_STAT_AREA]
    i = int(np.argmax(areas)) + 1
    x, y, w, h = (int(stats[i, c]) for c in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP,
                                            cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
    return {
        "found": True,
        "area": int(stats[i, cv2.CC_STAT_AREA]),
        "n_blobs": int(n_labels - 1),
        "centroid_uv": (float(centroids[i, 0]), float(centroids[i, 1])),
        "bbox": (x, y, w, h),
    }


def sample_depth(depth: np.ndarray, uv: tuple[float, float], k: int = 1) -> float:
    """Median of the finite depths in the (2k+1)^2 window centred on pixel ``uv``.

    A bare single-pixel read is fine geometrically -- the sphere surface is normal to
    the ray at the projected centre, so the depth gradient there is zero -- but the
    median rejects an edge pixel if the centroid lands a hair off the blob.
    """
    h, w = depth.shape[:2]
    u, v = int(round(uv[0])), int(round(uv[1]))
    if not (0 <= u < w and 0 <= v < h):
        return float("nan")
    patch = depth[max(0, v - k):v + k + 1, max(0, u - k):u + k + 1]
    finite = patch[np.isfinite(patch)]
    return float(np.median(finite)) if finite.size else float("nan")


def diff_stats(a: np.ndarray, b: np.ndarray, thresh: int = 3) -> dict:
    """Per-pixel change between two uint8 RGB frames.

    ``thresh`` is in 0-255 units and exists to absorb RTX temporal noise; anything
    that moves a real object out of frame changes pixels by far more than 3.
    """
    d = np.abs(a[..., :3].astype(np.int16) - b[..., :3].astype(np.int16)).max(axis=-1)
    mask = d > thresh
    n = int(mask.sum())
    out = {"n_changed": n, "frac": n / float(mask.size), "max_delta": int(d.max()),
           "bbox": None, "centroid_uv": None, "mask": mask}
    if n:
        ys, xs = np.nonzero(mask)
        out["bbox"] = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        out["centroid_uv"] = (float(xs.mean()), float(ys.mean()))
    return out


def quadrant_fractions(mask: np.ndarray) -> dict:
    """Fraction of a boolean mask's set pixels falling in each image quadrant."""
    h, w = mask.shape[:2]
    total = float(mask.sum())
    if total == 0:
        return {k: 0.0 for k in ("upper_left", "upper_right", "lower_left", "lower_right")}
    return {
        "upper_left": float(mask[: h // 2, : w // 2].sum()) / total,
        "upper_right": float(mask[: h // 2, w // 2:].sum()) / total,
        "lower_left": float(mask[h // 2:, : w // 2].sum()) / total,
        "lower_right": float(mask[h // 2:, w // 2:].sum()) / total,
    }


def run_self_test() -> int:
    """Exercise every pure function above on synthetic data. No Isaac, no GPU."""
    print("=" * 78)
    print("SELF TEST — pure geometry and image analysis, no sim")
    print("=" * 78)
    fails: list[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")
        if not ok:
            fails.append(name)

    # --- projection ---------------------------------------------------------
    W, H = 320, 240
    focal, aperture = 7.34, 20.955
    fx = W * focal / aperture
    K = np.array([[fx, 0.0, W * 0.5], [0.0, fx, H * 0.5], [0.0, 0.0, 1.0]])
    check("K matches the docs/camera_integration.md ZED values", abs(fx - 112.08) < 0.05,
          f"fx = {fx:.4f}")
    half_fov = math.degrees(math.atan(0.5 * aperture / focal))
    check("horizontal half-FOV is the reward's 55 deg cone", abs(half_fov - 55.0) < 0.05,
          f"{half_fov:.4f} deg")
    u, v = project(np.array([0.0, 0.0, 0.4]), K)
    check("on-axis point projects to the principal point", abs(u - 160) < 1e-9 and abs(v - 120) < 1e-9,
          f"({u:.3f}, {v:.3f})")

    # Every sphere must land inside the frame, or the render tells us nothing.
    preds = {}
    for _key, label, _c, p in VISIBLE_SPHERES:
        pu, pv = project(np.array(p), K)
        preds[label] = (pu, pv)
        check(f"{label} predicted inside the frame", 0 <= pu < W and 0 <= pv < H,
              f"({pu:.1f}, {pv:.1f})")
    # ... and be separated, which is the whole point of the new layout.
    r_px = {label: fx * SPHERE_RADIUS / p[2] for _k, label, _c, p in VISIBLE_SPHERES}
    labels = list(preds)
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            a, b = labels[i], labels[j]
            d = math.dist(preds[a], preds[b])
            check(f"{a}/{b} discs do not overlap", d > r_px[a] + r_px[b],
                  f"centres {d:.1f} px apart, radii {r_px[a]:.1f}+{r_px[b]:.1f}")
    behind_z = dict((s[1], s[3]) for s in SPHERES)["white"][2]
    check("white sphere is behind the lens", behind_z < 0, f"z = {behind_z}")

    # --- surface-depth model ------------------------------------------------
    z_exp = expected_surface_z(np.array([0.0, 0.0, 0.4]), SPHERE_RADIUS)
    check("on-axis surface depth is centre minus radius", abs(z_exp - 0.37) < 1e-12,
          f"{z_exp:.6f}")
    p = np.array([0.30, 0.12, 0.60])
    z_exp = expected_surface_z(p, SPHERE_RADIUS)
    D = float(np.linalg.norm(p))
    check("off-axis surface depth shrinks by the ray-foreshortened radius",
          abs(z_exp - 0.60 * (1 - SPHERE_RADIUS / D)) < 1e-12, f"{z_exp:.6f} (D = {D:.4f})")
    check("off-axis surface offset is less than the radius", 0.60 - z_exp < SPHERE_RADIUS,
          f"offset = {0.60 - z_exp:.6f} m")

    # --- colour masks and centroids on a synthetic frame --------------------
    # Grey background at the DIM value the 2026-08-13 run actually measured, so the
    # masks are proven to work at the lighting level this scene really has.
    frame = np.full((H, W, 3), 70, dtype=np.uint8)
    truth = {}
    for _key, label, rgb, p_opt in VISIBLE_SPHERES:
        cu, cv_ = project(np.array(p_opt), K)
        rad = max(3, int(round(fx * SPHERE_RADIUS / p_opt[2])))
        colour = tuple(int(round(c * 120)) for c in rgb)  # dim, like the real render
        cv2.circle(frame, (int(round(cu)), int(round(cv_))), rad, colour, -1)
        truth[label] = (cu, cv_, rad)
    for _key, label, _rgb, _p in VISIBLE_SPHERES:
        blob = largest_blob(colour_mask(frame, label))
        cu, cv_, rad = truth[label]
        ok = blob["found"] and math.dist(blob["centroid_uv"], (cu, cv_)) < 1.0
        check(f"{label} mask centroid recovers the drawn centre", ok,
              f"got {np.round(blob['centroid_uv'], 2)} want ({cu:.2f}, {cv_:.2f}) "
              f"area {blob['area']} blobs {blob['n_blobs']}")
        check(f"{label} mask is a single blob", blob["n_blobs"] == 1, f"{blob['n_blobs']}")
    check("no white detected in an all-colour frame",
          not largest_blob(colour_mask(frame, "white"))["found"])
    white_frame = frame.copy()
    cv2.circle(white_frame, (40, 40), 8, (240, 240, 240), -1)
    check("white mask fires on an actual white blob",
          largest_blob(colour_mask(white_frame, "white"))["found"])

    # --- depth sampling -----------------------------------------------------
    depth = np.full((H, W), np.inf, dtype=np.float32)
    depth[100:140, 140:180] = 0.37
    check("depth sample reads the plateau", abs(sample_depth(depth, (160.0, 120.0)) - 0.37) < 1e-6)
    check("depth sample off the plateau is nan", math.isnan(sample_depth(depth, (5.0, 5.0))))
    check("depth sample out of bounds is nan", math.isnan(sample_depth(depth, (-3.0, 5.0))))

    # --- frame differencing -------------------------------------------------
    a = np.full((H, W, 3), 60, dtype=np.uint8)
    b = a.copy()
    cv2.rectangle(b, (200, 150), (260, 200), (255, 255, 255), -1)
    st = diff_stats(a, b)
    check("diff finds the introduced rectangle", st["n_changed"] == 61 * 51,
          f"{st['n_changed']} px")
    check("diff bbox matches the rectangle", st["bbox"] == (200, 150, 260, 200), f"{st['bbox']}")
    check("identical frames diff to nothing", diff_stats(a, a.copy())["n_changed"] == 0)
    q = quadrant_fractions(st["mask"])
    check("a lower-right rectangle reports as lower-right", q["lower_right"] == 1.0, f"{q}")
    check("empty mask quadrants are all zero",
          quadrant_fractions(np.zeros((H, W), bool))["lower_right"] == 0.0)

    print("=" * 78)
    if fails:
        print(f"SELF TEST FAILED — {len(fails)} check(s): {fails}")
        return 1
    print("SELF TEST PASSED — geometry, masks, depth sampling and differencing all OK.")
    print("=" * 78)
    return 0


# ---------------------------------------------------------------------------
# CLI. --self_test returns before the app is ever launched.
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser(description="Quantitative sim wrist-camera verification (6.1).")
parser.add_argument("--self_test", action="store_true",
                    help="Run the pure-python checks and exit. Does NOT launch Isaac Sim.")
parser.add_argument("--mount", choices=sorted(MOUNTS), default="urdf",
                    help="link6->optical transform. 'urdf' is the real, fixed one.")
parser.add_argument("--cam_width", type=int, default=320,
                    help="Render width. NOT --width, which AppLauncher takes for the Kit window.")
parser.add_argument("--cam_height", type=int, default=240, help="Render height.")
parser.add_argument("--focal_length", type=float, default=7.34,
                    help="cm. docs/camera_integration.md sec.3 / zed_live_isaac.py.")
parser.add_argument("--horizontal_aperture", type=float, default=20.955,
                    help="Isaac 35mm-spherical default, as used by the ZED scripts.")
parser.add_argument("--clip_near", type=float, default=0.05)
parser.add_argument("--clip_far", type=float, default=5.0)
parser.add_argument("--pixel_tol", type=float, default=5.0, help="px, gate on |du| and |dv|.")
parser.add_argument("--depth_tol", type=float, default=0.01, help="m, gate on dz_surface.")
parser.add_argument("--warmup_steps", type=int, default=48,
                    help="Sim steps before a frame is read, so RTX has converged.")
parser.add_argument("--out_dir", type=str, default="outputs/sim_camera_verification")
parser.add_argument("--report", type=str,
                    default="scripts/analysis/sim_camera_verification_report.md")
parser.add_argument("--keep_housing", action="store_true",
                    help="Do NOT hide the ZED housing visual (shows the 44.7%% occlusion).")
parser.add_argument("--skip_occluder_test", action="store_true",
                    help="Skip CHECK 6 (the runtime visibility toggles).")
parser.add_argument("--gui", action="store_true", help="Run with a window instead of headless.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.self_test:
    raise SystemExit(run_self_test())

# RTX sensors only produce data when cameras are enabled.
args_cli.enable_cameras = True
args_cli.headless = not args_cli.gui

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import isaaclab.utils.math as math_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg, RigidObject, RigidObjectCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import Camera, CameraCfg  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from pxr import UsdGeom  # noqa: E402

from isaac_so_arm101.robots.dual_piper import DUAL_PIPER_CFG  # noqa: E402

OPTICAL_OFFSET_POS, OPTICAL_OFFSET_QUAT = MOUNTS[args_cli.mount]
# Square pixels by construction. See the module docstring: Camera reports f_y = f_x
# unconditionally, so if the vertical aperture is left to be conformed to the render
# aspect the reported intrinsics stop describing the rendered image. CHECK 2 verifies.
VERTICAL_APERTURE = args_cli.horizontal_aperture * args_cli.cam_height / args_cli.cam_width


# ---------------------------------------------------------------------------
# Scene: ground, dome light, one dual Piper, six visual-only spheres, one Camera.
# ---------------------------------------------------------------------------


@configclass
class VerifySceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0),
    )
    robot = DUAL_PIPER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


scene_cfg = VerifySceneCfg(num_envs=1, env_spacing=4.0)

# Spheres: VISUAL ONLY. `collision_props` is omitted entirely so no CollisionAPI is
# ever applied; kinematic_enabled + disable_gravity mean they cannot fall or be
# pushed. Spawned parked far underground and repositioned by computation later.
for _key, _label, _colour, _p_opt in SPHERES:
    setattr(
        scene_cfg,
        _key,
        RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{_key}",
            spawn=sim_utils.SphereCfg(
                radius=SPHERE_RADIUS,
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=_colour, metallic=0.0, roughness=0.9
                ),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    kinematic_enabled=True, disable_gravity=True
                ),
                mass_props=sim_utils.MassPropertiesCfg(mass=1e-4),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=PARKED_POS),
        ),
    )

# A single `Camera`, not a `TiledCamera`: one env, 320x240, so this fits an 8 GB card
# with room to spare, and `Camera` is the sensor whose `intrinsic_matrices` the checks
# below read back.
scene_cfg.wrist_cam = CameraCfg(
    prim_path="{ENV_REGEX_NS}/Robot/left_link6/wrist_cam",
    update_period=0.0,
    width=args_cli.cam_width,
    height=args_cli.cam_height,
    data_types=["rgb", "distance_to_image_plane"],
    # MUST be True here. It defaults to False, and with it off `Camera._update_poses`
    # is called only from `Camera.reset()` — which `sim.reset()` alone never reaches —
    # so `data.pos_w` / `data.quat_w_world` stay at the zeros `_create_buffers` left
    # them at. A zero quaternion then normalises to NaN in `quat_w_ros`, and since
    # every sphere below is placed THROUGH that pose, the whole scene silently lands
    # at NaN and renders nothing. Costs an XformPrimView read per frame; irrelevant
    # for a 1-env check, and being one frame stale would break the reprojection.
    update_latest_camera_pose=True,
    spawn=sim_utils.PinholeCameraCfg(
        focal_length=args_cli.focal_length,
        horizontal_aperture=args_cli.horizontal_aperture,
        vertical_aperture=VERTICAL_APERTURE,
        clipping_range=(args_cli.clip_near, args_cli.clip_far),
    ),
    offset=CameraCfg.OffsetCfg(
        pos=OPTICAL_OFFSET_POS, rot=OPTICAL_OFFSET_QUAT, convention="ros"
    ),
)


# ---------------------------------------------------------------------------
# Reporting. Written incrementally so a crash in a later CHECK cannot cost the
# numbers an earlier one already produced.
# ---------------------------------------------------------------------------


class Report:
    def __init__(self, path: str) -> None:
        self.path = path
        self.lines: list[str] = []
        self.failures: list[str] = []

    def w(self, line: str = "") -> None:
        self.lines.append(line)

    def echo(self, line: str = "") -> None:
        print(line, flush=True)
        self.lines.append(line)

    def fail(self, msg: str) -> None:
        self.failures.append(msg)
        print(f"  ** PROBLEM: {msg}", flush=True)

    def flush(self) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "w") as fh:
            fh.write("\n".join(self.lines) + "\n")


def banner(rep: Report, n: int, title: str) -> None:
    print(f"\n{'=' * 78}\nCHECK {n} — {title}\n{'=' * 78}", flush=True)
    rep.w()
    rep.w(f"## CHECK {n} — {title}")
    rep.w()


# ---------------------------------------------------------------------------
# Stage helpers.
# ---------------------------------------------------------------------------


def set_link_visuals(stage, link_names, visible: bool) -> list[str]:
    """Show/hide the `.../visuals` Xform of the named links. Collisions untouched.

    Robot meshes are inside instanceable references, so this targets the `visuals`
    Xform whose invisibility the instance proxies inherit (trap 2 in the docstring).
    """
    wanted = set(link_names)
    touched: list[str] = []
    for prim in stage.Traverse():
        if prim.GetName() != "visuals":
            continue
        parent = prim.GetParent()
        if parent is None or parent.GetName() not in wanted:
            continue
        if not prim.IsA(UsdGeom.Imageable):
            continue
        im = UsdGeom.Imageable(prim)
        im.MakeVisible() if visible else im.MakeInvisible()
        touched.append(str(prim.GetPath()))
    return touched


def hide_zed_housing(stage, rep: Report) -> None:
    """Make the ZED housing box invisible (trap 1). Collisions are never touched."""
    if args_cli.keep_housing:
        rep.echo("  --keep_housing: housing left VISIBLE; expect it to fill ~45% of the frame.")
        return
    hidden = set_link_visuals(stage, (HOUSING_LINK,), visible=False)
    for path in hidden:
        rep.echo(f"  hidden  {path}")
    if not hidden:
        rep.fail(f"no '/visuals' Xform found under {HOUSING_LINK} — housing NOT hidden")


# ---------------------------------------------------------------------------
# Main.
# ---------------------------------------------------------------------------


def main() -> None:
    rep = Report(args_cli.report)
    os.makedirs(args_cli.out_dir, exist_ok=True)

    rep.w("# Sim camera verification — sphere layout + depth check (6.1)")
    rep.w()
    rep.w(f"- script: `scripts/analysis/sim_camera_verification.py --mount {args_cli.mount}`")
    rep.w(f"- render: single `isaaclab.sensors.Camera`, 1 env, "
          f"{args_cli.cam_width}x{args_cli.cam_height}")
    rep.w(f"- lens: focal {args_cli.focal_length} cm, horizontal aperture "
          f"{args_cli.horizontal_aperture}, vertical aperture {VERTICAL_APERTURE:.6f}, "
          f"clip ({args_cli.clip_near}, {args_cli.clip_far}) — the ZED values from "
          "`docs/camera_integration.md` sec.3")
    rep.w(f"- mount: pos `{OPTICAL_OFFSET_POS}` quat wxyz ROS `{OPTICAL_OFFSET_QUAT}`")
    rep.w(f"- gates: |du|,|dv| <= {args_cli.pixel_tol} px, |dz_surface| <= "
          f"{args_cli.depth_tol * 100:.1f} cm")
    rep.w(f"- artefacts: `{args_cli.out_dir}/`")
    rep.flush()

    sim = SimulationContext(SimulationCfg(dt=1.0 / 60.0, device=args_cli.device))
    scene = InteractiveScene(scene_cfg)
    stage = sim.stage

    print("=" * 78)
    print("SIM CAMERA VERIFICATION (6.1)")
    print("=" * 78, flush=True)

    # Must happen before sim.reset(): editing prims under the robot once the PhysX
    # views exist triggers a resync that nulls the articulation view.
    banner(rep, 0, "scene setup")
    hide_zed_housing(stage, rep)
    rep.flush()

    sim.reset()

    robot = scene["robot"]
    cam: Camera = scene["wrist_cam"]

    # Hold the arms at the cfg defaults, re-sent every step so gravity cannot sag them.
    q0 = robot.data.default_joint_pos.clone()
    robot.write_joint_state_to_sim(q0, torch.zeros_like(q0))

    def hold(n: int) -> None:
        for _ in range(n):
            robot.set_joint_position_target(q0)
            robot.write_data_to_sim()
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim.get_physics_dt())

    hold(12)

    # -----------------------------------------------------------------------
    banner(rep, 1, "camera world pose — sensor vs PhysX composition")
    # -----------------------------------------------------------------------
    cam_pos = cam.data.pos_w[0].double().cpu().numpy()
    cam_quat = cam.data.quat_w_ros[0].double().cpu().numpy()

    bid = robot.body_names.index("left_link6")
    link_pos = robot.data.body_pos_w[:, bid, :]
    link_quat = robot.data.body_quat_w[:, bid, :]
    off_p = torch.tensor([OPTICAL_OFFSET_POS], device=link_pos.device, dtype=link_pos.dtype)
    off_q = torch.tensor([OPTICAL_OFFSET_QUAT], device=link_pos.device, dtype=link_pos.dtype)
    physx_pos, physx_quat = math_utils.combine_frame_transforms(
        link_pos, link_quat, off_p, off_q
    )
    physx_pos = physx_pos[0].double().cpu().numpy()
    physx_quat = physx_quat[0].double().cpu().numpy()

    d_pos_mm = float(np.linalg.norm(cam_pos - physx_pos) * 1e3)
    dot = abs(float(np.dot(cam_quat, physx_quat)))
    d_rot_deg = math.degrees(2.0 * math.acos(min(1.0, dot)))

    rep.echo(f"  Camera.data.pos_w        = {np.round(cam_pos, 6)}")
    rep.echo(f"  Camera.data.quat_w_ros   = {np.round(cam_quat, 6)}")
    rep.echo(f"  PhysX link6 x mount pos  = {np.round(physx_pos, 6)}")
    rep.echo(f"  PhysX link6 x mount quat = {np.round(physx_quat, 6)}")
    rep.echo(f"  disagreement             = {d_pos_mm:.4f} mm, {d_rot_deg:.4f} deg")
    if d_pos_mm > 1.0 or d_rot_deg > 0.5:
        rep.fail(f"sensor pose and PhysX composition disagree ({d_pos_mm:.3f} mm, "
                 f"{d_rot_deg:.3f} deg) — the offset the renderer uses is not the one "
                 "the checks below assume")
    rep.flush()

    # -----------------------------------------------------------------------
    banner(rep, 2, "intrinsics, read back off the live sensor")
    # -----------------------------------------------------------------------
    K = cam.data.intrinsic_matrices[0].double().cpu().numpy()
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    rep.echo("  K (Camera.data.intrinsic_matrices[0]):")
    for row in K:
        rep.echo(f"    [{row[0]:10.4f} {row[1]:10.4f} {row[2]:10.4f}]")
    rep.echo(f"  fx = {fx:.4f}   fy = {fy:.4f}   cx = {cx:.4f}   cy = {cy:.4f}")
    rep.echo(f"  horizontal half-FOV from fx = "
             f"{math.degrees(math.atan(0.5 * args_cli.cam_width / fx)):.4f} deg")
    rep.echo(f"  vertical   half-FOV from fy = "
             f"{math.degrees(math.atan(0.5 * args_cli.cam_height / fy)):.4f} deg")

    # Cross-check fy against the aperture actually authored on the prim. `Camera`
    # hardcodes f_y = f_x; if the prim's vertical aperture does not agree, the
    # reported intrinsics do not describe the rendered image, which is exactly the
    # top-edge disagreement HANDOFF_wrist_cam_render_2026-08-13.md sec.5 recorded.
    cam_prim = UsdGeom.Camera(stage.GetPrimAtPath(CAMERA_PATH))
    if cam_prim:
        v_ap = float(cam_prim.GetVerticalApertureAttr().Get())
        h_ap = float(cam_prim.GetHorizontalApertureAttr().Get())
        f_prim = float(cam_prim.GetFocalLengthAttr().Get())
        fy_implied = args_cli.cam_height * f_prim / v_ap
        rep.echo(f"  prim attrs: focal {f_prim:.6f}  h_aperture {h_ap:.6f}  "
                 f"v_aperture {v_ap:.6f}")
        rep.echo(f"  fy implied by the prim's vertical aperture = {fy_implied:.4f} "
                 f"(reported {fy:.4f}, delta {abs(fy_implied - fy):.4f})")
        if abs(fy_implied - fy) > 0.5:
            rep.fail(f"reported fy ({fy:.3f}) does not match the prim's vertical "
                     f"aperture ({fy_implied:.3f}) — vertical predictions below are "
                     "not trustworthy")
    else:
        rep.echo(f"  (no UsdGeom.Camera at {CAMERA_PATH} — aperture cross-check skipped)")
    rep.flush()

    # -----------------------------------------------------------------------
    banner(rep, 3, "sphere layout — placed through the live camera pose")
    # -----------------------------------------------------------------------
    R_opt = math_utils.matrix_from_quat(cam.data.quat_w_ros)[0].double().cpu().numpy()
    cam_t = torch.tensor(cam_pos, device=robot.device, dtype=torch.float32)

    for key, label, _c, p_opt in SPHERES:
        obj: RigidObject = scene[key]
        p_w = cam_t + torch.tensor(R_opt @ np.array(p_opt), device=robot.device,
                                   dtype=torch.float32)
        quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=robot.device, dtype=torch.float32)
        obj.write_root_pose_to_sim(torch.cat([p_w, quat]).unsqueeze(0))

    hold(args_cli.warmup_steps)

    # Read the world positions back out of the sim and re-express them in the optical
    # frame. If placement is exact these reproduce the spec to float precision; if a
    # transform is wrong it shows up here rather than cancelling out of the projection.
    R_inv = R_opt.T
    p_opt_actual: dict[str, np.ndarray] = {}
    rep.w("| sphere | spec optical (x, y, z) | read back from sim | residual (mm) |")
    rep.w("|---|---|---|---|")
    for key, label, _c, p_opt in SPHERES:
        obj = scene[key]
        p_w = obj.data.root_pos_w[0].double().cpu().numpy()
        p_o = R_inv @ (p_w - cam_pos)
        p_opt_actual[key] = p_o
        resid = float(np.linalg.norm(p_o - np.array(p_opt)) * 1e3)
        rep.echo(f"  {label:8s} spec {np.round(p_opt, 4)}  readback {np.round(p_o, 6)}"
                 f"  residual {resid:.4f} mm")
        rep.w(f"| {label} | ({p_opt[0]:+.3f}, {p_opt[1]:+.3f}, {p_opt[2]:+.3f}) | "
              f"({p_o[0]:+.6f}, {p_o[1]:+.6f}, {p_o[2]:+.6f}) | {resid:.4f} |")
        if resid > 1.0:
            rep.fail(f"{label} placed {resid:.2f} mm from its specified optical position")
    rep.flush()

    # -----------------------------------------------------------------------
    # Grab the frame everything else is measured on.
    # -----------------------------------------------------------------------
    def grab() -> tuple[np.ndarray, np.ndarray]:
        rgb = cam.data.output["rgb"][0].cpu().numpy()[..., :3].astype(np.uint8)
        depth = cam.data.output["distance_to_image_plane"][0].cpu().numpy()
        return rgb, np.squeeze(depth).astype(np.float64)

    rgb, depth = grab()
    cv2.imwrite(f"{args_cli.out_dir}/frame_rgb.png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    np.save(f"{args_cli.out_dir}/frame_depth.npy", depth)
    finite = depth[np.isfinite(depth)]
    dvis = np.zeros(depth.shape, np.uint8)
    if finite.size:
        lo, hi = float(finite.min()), float(np.percentile(finite, 99))
        dvis = np.clip((depth - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
        dvis[~np.isfinite(depth)] = 0
    cv2.imwrite(f"{args_cli.out_dir}/frame_depth.png", cv2.applyColorMap(dvis, cv2.COLORMAP_TURBO))

    # -----------------------------------------------------------------------
    banner(rep, 4, "predicted vs actual pixel, and depth vs true optical Z")
    # -----------------------------------------------------------------------
    rep.echo(f"  frame: {rgb.shape[1]}x{rgb.shape[0]}  rgb mean {rgb.mean():.1f}  "
             f"max {rgb.max()}  finite depth px {int(np.isfinite(depth).sum())}/{depth.size}")
    if rgb.max() < 20:
        rep.fail("the frame is essentially black — RTX did not converge; raise --warmup_steps")

    rep.w()
    rep.w("Gate on `dz_surface`, not `dz_centre`: the depth buffer sees the sphere's "
          "front surface, which for r = 0.03 m sits up to 3 cm nearer than its centre. "
          "`z_expected = Cz * (1 - r/|C|)`. `dz_centre` should land at very nearly -r.")
    rep.w()
    rep.w("| sphere | u_pred | v_pred | u_act | v_act | \\|du\\| | \\|dv\\| | blobs | area px | "
          "z_true | z_expected | z_depth | dz_surface (cm) | dz_centre (cm) |")
    rep.w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")

    overlay = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
    n_pixel_fail = n_depth_fail = 0
    for key, label, _c, _spec in VISIBLE_SPHERES:
        p_o = p_opt_actual[key]
        u_pred, v_pred = project(p_o, K)
        blob = largest_blob(colour_mask(rgb, label))
        z_true = float(p_o[2])
        z_exp = expected_surface_z(p_o, SPHERE_RADIUS)

        if not blob["found"]:
            rep.echo(f"  {label:8s} predicted ({u_pred:7.2f}, {v_pred:7.2f})  NOT FOUND in frame")
            rep.fail(f"{label} does not appear in the render at all "
                     f"(predicted {u_pred:.1f}, {v_pred:.1f})")
            rep.w(f"| {label} | {u_pred:.2f} | {v_pred:.2f} | — | — | — | — | 0 | 0 | "
                  f"{z_true:.4f} | {z_exp:.4f} | — | — | — |")
            n_pixel_fail += 1
            n_depth_fail += 1
            continue

        u_act, v_act = blob["centroid_uv"]
        du, dv = abs(u_pred - u_act), abs(v_pred - v_act)
        z_meas = sample_depth(depth, (u_act, v_act))
        dz_s = z_meas - z_exp
        dz_c = z_meas - z_true
        area_expected = math.pi * (fx * SPHERE_RADIUS / z_true) ** 2

        rep.echo(f"  {label:8s} pred ({u_pred:7.2f}, {v_pred:7.2f})  act ({u_act:7.2f}, "
                 f"{v_act:7.2f})  |du| {du:6.2f}  |dv| {dv:6.2f}  blobs {blob['n_blobs']}  "
                 f"area {blob['area']:5d} (round disc would be {area_expected:.0f})")
        rep.echo(f"           z_true {z_true:.4f}  z_expected {z_exp:.4f}  z_depth "
                 f"{z_meas:.4f}  dz_surface {dz_s * 100:+.3f} cm  dz_centre {dz_c * 100:+.3f} cm")
        rep.w(f"| {label} | {u_pred:.2f} | {v_pred:.2f} | {u_act:.2f} | {v_act:.2f} | "
              f"{du:.2f} | {dv:.2f} | {blob['n_blobs']} | {blob['area']} | {z_true:.4f} | "
              f"{z_exp:.4f} | {z_meas:.4f} | {dz_s * 100:+.3f} | {dz_c * 100:+.3f} |")

        if du > args_cli.pixel_tol or dv > args_cli.pixel_tol:
            rep.fail(f"{label} reprojection error |du|={du:.2f} |dv|={dv:.2f} px exceeds "
                     f"the {args_cli.pixel_tol} px gate")
            n_pixel_fail += 1
        if not math.isfinite(dz_s) or abs(dz_s) > args_cli.depth_tol:
            rep.fail(f"{label} depth error dz_surface={dz_s * 100:+.3f} cm exceeds the "
                     f"{args_cli.depth_tol * 100:.1f} cm gate")
            n_depth_fail += 1
        if blob["n_blobs"] > 1:
            rep.echo(f"           note: {blob['n_blobs']} blobs matched {label}'s hue; "
                     "the largest was used. Possible occlusion or a same-hue material.")
        if blob["area"] < 0.6 * area_expected:
            rep.echo(f"           note: blob is {blob['area'] / area_expected:.0%} of a full "
                     "disc — likely partly occluded or clipped.")

        cv2.drawMarker(overlay, (int(round(u_pred)), int(round(v_pred))), (255, 255, 255),
                       cv2.MARKER_CROSS, 11, 1)
        cv2.circle(overlay, (int(round(u_act)), int(round(v_act))), 6, (255, 255, 255), 1)

    cv2.imwrite(f"{args_cli.out_dir}/frame_annotated.png", overlay)
    rep.w()
    rep.w(f"Cross = predicted, circle = measured centroid: `{args_cli.out_dir}/"
          "frame_annotated.png`.")
    rep.echo(f"  -> {n_pixel_fail}/{len(VISIBLE_SPHERES)} spheres over the pixel gate, "
             f"{n_depth_fail}/{len(VISIBLE_SPHERES)} over the depth gate")
    rep.flush()

    # -----------------------------------------------------------------------
    banner(rep, 5, "the sphere behind the lens must not appear")
    # -----------------------------------------------------------------------
    # Two proofs. The mask is the direct one; the differential is the conclusive one,
    # because the arm's own light-grey links can satisfy a white mask and a raw pixel
    # count could not tell them apart from the sphere.
    white_blob = largest_blob(colour_mask(rgb, "white"))
    rep.echo(f"  white-ish pixels in the frame: {int(colour_mask(rgb, 'white').sum())} "
             f"(largest blob {white_blob['area']} px, bbox {white_blob['bbox']})")
    rep.echo("  those may be robot links, so the mask alone is not the proof — "
             "differencing is:")

    behind: RigidObject = scene[BEHIND_KEY]
    parked = torch.tensor([[*PARKED_POS, 1.0, 0.0, 0.0, 0.0]], device=robot.device,
                          dtype=torch.float32)
    behind.write_root_pose_to_sim(parked)
    hold(args_cli.warmup_steps)
    rgb_parked, _ = grab()
    st = diff_stats(rgb, rgb_parked)
    cv2.imwrite(f"{args_cli.out_dir}/behind_sphere_parked.png",
                cv2.cvtColor(rgb_parked, cv2.COLOR_RGB2BGR))

    rep.echo(f"  frame with the white sphere at optical (0, 0, -0.40) vs the same frame "
             f"with it parked at world {PARKED_POS}:")
    rep.echo(f"    changed pixels {st['n_changed']} ({st['frac'] * 100:.4f}%), "
             f"max delta {st['max_delta']}/255, bbox {st['bbox']}")
    if st["n_changed"] == 0:
        rep.echo("    -> the behind-camera sphere contributes NOTHING to the frame. "
                 "Correct: it is behind the lens.")
    else:
        rep.fail(f"removing the behind-camera sphere changed {st['n_changed']} pixels "
                 f"(max delta {st['max_delta']}/255) — it IS influencing the render")
    rep.w()
    rep.w(f"- white-mask pixels in frame: {int(colour_mask(rgb, 'white').sum())} "
          "(robot links can satisfy this mask; not decisive on its own)")
    rep.w(f"- **differential test**: removing the behind-camera sphere changed "
          f"**{st['n_changed']}** pixels ({st['frac'] * 100:.4f}%), max delta "
          f"{st['max_delta']}/255")
    rep.w(f"- verdict: {'PASS — it is not in the frame' if st['n_changed'] == 0 else 'FAIL — it is in the frame'}")

    # Put it back so CHECK 6 diffs against the same scene CHECK 4 measured.
    p_w = cam_t + torch.tensor(R_opt @ np.array(dict((s[0], s[3]) for s in SPHERES)[BEHIND_KEY]),
                               device=robot.device, dtype=torch.float32)
    behind.write_root_pose_to_sim(
        torch.cat([p_w, torch.tensor([1.0, 0.0, 0.0, 0.0], device=robot.device)]).unsqueeze(0)
    )
    hold(args_cli.warmup_steps)
    rep.flush()

    # -----------------------------------------------------------------------
    banner(rep, 6, "what is the white angular shape in the lower right?")
    # -----------------------------------------------------------------------
    if args_cli.skip_occluder_test:
        rep.echo("  --skip_occluder_test: not run.")
        rep.flush()
        return

    # Two candidates, tested the same way: hide one group's visuals, re-render, and
    # diff. Whatever disappears WAS that group. The handoff's hypothesis is the right
    # arm; the competing one is the LEFT arm's own gripper, which under the corrected
    # mount sits at roughly 38.7 deg right / 35.0 deg down — i.e. lower right, which
    # is exactly where the shape was seen. Both are measured rather than argued.
    rgb_base, _ = grab()
    cv2.imwrite(f"{args_cli.out_dir}/occluder_base.png",
                cv2.cvtColor(rgb_base, cv2.COLOR_RGB2BGR))
    rep.w("| candidate | links hidden | pixels changed | % of frame | bbox (x0,y0,x1,y1) | "
          "centroid (u,v) | share in lower-right quadrant |")
    rep.w("|---|---|---|---|---|---|---|")

    for name, links in (("right arm", RIGHT_ARM_LINKS),
                        ("left gripper (own fingers)", LEFT_GRIPPER_LINKS)):
        touched = set_link_visuals(stage, links, visible=False)
        if not touched:
            rep.echo(f"  {name}: no '/visuals' Xforms matched {links} — skipped")
            rep.w(f"| {name} | none matched | — | — | — | — | — |")
            continue
        hold(args_cli.warmup_steps)

        # Toggling a visibility attribute should not disturb physics, but the prior
        # session's note about post-reset prim edits nulling the articulation view is
        # worth a guard rather than a silent wrong answer.
        alive = bool(torch.isfinite(robot.data.body_pos_w).all())
        rgb_hidden, _ = grab()
        st = diff_stats(rgb_base, rgb_hidden)
        q = quadrant_fractions(st["mask"])
        tag = name.split()[0].lower()
        cv2.imwrite(f"{args_cli.out_dir}/occluder_hidden_{tag}.png",
                    cv2.cvtColor(rgb_hidden, cv2.COLOR_RGB2BGR))
        cv2.imwrite(f"{args_cli.out_dir}/occluder_mask_{tag}.png",
                    (st["mask"].astype(np.uint8) * 255))

        rep.echo(f"  {name}: hid {len(touched)} visuals; {st['n_changed']} px changed "
                 f"({st['frac'] * 100:.2f}%), bbox {st['bbox']}, centroid "
                 f"{None if st['centroid_uv'] is None else np.round(st['centroid_uv'], 1)}")
        rep.echo(f"    quadrant shares: {({k: round(v, 3) for k, v in q.items()})}"
                 f"   articulation alive: {alive}")
        rep.w(f"| {name} | {len(touched)} | {st['n_changed']} | {st['frac'] * 100:.2f}% | "
              f"{st['bbox']} | "
              f"{None if st['centroid_uv'] is None else tuple(round(c, 1) for c in st['centroid_uv'])} | "
              f"{q['lower_right'] * 100:.1f}% |")
        if not alive:
            rep.fail(f"the articulation view went non-finite after hiding {name} — "
                     "re-run with --skip_occluder_test and treat this result as void")

        set_link_visuals(stage, links, visible=True)
        hold(8)

    rep.w()
    rep.w("Read this as: whichever candidate accounts for the pixels in the lower-right "
          "quadrant is the white shape. Before/after frames and the difference masks are "
          f"in `{args_cli.out_dir}/occluder_*.png`.")
    rep.flush()


try:

    main()
except KeyboardInterrupt:
    print("\ninterrupted")
except Exception:
    traceback.print_exc()
finally:
    sys.stdout.flush()
    # simulation_app.close() routinely hangs for minutes holding GPU memory; everything
    # is flushed by this point, so exit hard.
    os._exit(0)
