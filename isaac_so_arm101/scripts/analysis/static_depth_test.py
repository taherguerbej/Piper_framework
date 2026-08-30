"""Depth test on the static-arm setup, with a live RGB + depth window.

Why this script exists rather than another pass on ``sim_camera_verification.py``:

* That script mounts its camera through ``CameraCfg.offset`` and then trusts
  ``Camera.data.pos_w`` to place the test spheres. On 2026-08-14 that readback was
  found to disagree with the PhysX-composed pose by 344.6 mm / 78.4 deg, so the
  spheres were written to world positions the renderer was not looking at, and every
  downstream check failed for one upstream reason.
* Its CHECK 3 "0.0000 mm residual" was vacuous: it round-trips
  optical -> world -> optical through the *same* pose in both directions, so the
  residual is zero by construction however wrong that pose is.

This script instead follows ``live_camera_view.py``, which visually confirmed the
corrected mount on 2026-08-14: the camera prim is a plain USD Camera spawned at a
directly-set local transform under ``left_link6``, and the Isaac Lab ``Camera`` sensor
is attached to that existing prim with ``spawn=None`` and an IDENTITY offset. The
sensor is used only for what it is good at -- rendering, live intrinsics and depth --
and never as the source of the mount transform.

The one transform is composed to world exactly once (CHECK 1), asserted against what
the renderer is actually keying off (CHECK 2), and every sphere world position is
derived from that single composition. The predicted pixel comes from the sphere's
optical-frame coordinates and the live intrinsics; the actual pixel comes from the
rendered image. Nothing is compared against itself.

What a PASS here does and does not mean
--------------------------------------
CHECK 4 places each sphere at ``CAM_P + R_OPT @ p_opt`` and CHECK 5 predicts the pixel
from the same ``p_opt``, so **the loop closes for whatever mount it is handed**. A run
with ``--mount preflip`` still scores sub-pixel on every sphere that is cleanly in view.
So a PASS establishes *the renderer keys off the PhysX composition rather than the stale
USD pose* -- the claim that disposes of CHECK 2's 344.6 mm NOTE -- and does NOT establish
that the mount is correct. (``--mount preflip`` does report problems, but only because it
aims the lens into clutter and two spheres get occluded; that is an accident of the
scene, not the gates working.)

``--place-mount`` is the negative control that closes the gap: it spawns the camera prim
at ``--mount`` while placing the spheres through a *different* mount, injecting a known
geometric error. The verdict inverts -- the gates are then required to fire. Each sphere
is additionally re-projected through the spawn mount ("truth"), which separates "the gates
fired because of the injected error" from "the gates fired because something else broke".

Run::

    .venv/bin/python -u scripts/analysis/static_depth_test.py                  # --mount urdf
    .venv/bin/python -u scripts/analysis/static_depth_test.py --mount preflip  # reproduce the bug
    # negative control -- lens at the correct mount, spheres placed through the buggy one:
    .venv/bin/python -u scripts/analysis/static_depth_test.py --place-mount preflip

Scope: reads ``DUAL_PIPER_CFG`` and changes nothing on disk. Does not import or touch
``perception/geometry.py``, ``ZED_OPTICAL_OFFSET_POS/QUAT`` or any training env cfg --
the mount transforms below are written out as literals for exactly that reason.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--mount",
    choices=["urdf", "preflip"],
    default="urdf",
    help="Which link6->optical transform to mount the camera with. 'urdf' is the "
         "corrected post-2026-08-14 mount; 'preflip' reproduces the 90 deg bug.",
)
parser.add_argument(
    "--place-mount",
    choices=["urdf", "preflip", "nudge"],
    default=None,
    help="NEGATIVE CONTROL. Mount used to place the spheres, when it should differ from "
         "the one the camera prim is spawned at (--mount). Defaults to --mount, i.e. the "
         "self-consistent normal run. Setting them to different values deliberately "
         "breaks the geometry, and the verdict INVERTS: the gates are then required to "
         "fire, and a clean pass means the gates have no teeth. 'nudge' is the GRADED "
         "control and the one to prefer: it perturbs the spawn mount by --nudge-deg / "
         "--nudge-mm, small enough that the spheres stay in frame, so the run can also "
         "confirm the render lands on the spawn-mount truth. urdf-vs-preflip is 90 deg "
         "apart, which throws every sphere off-frame and leaves only a coarse "
         "'not found' signal.",
)
parser.add_argument("--nudge-deg", type=float, default=5.0,
                    help="--place-mount nudge: rotation about the optical Y axis, degrees. "
                         "5 deg is ~9.8 px at 0.4 m with these intrinsics, i.e. clear of "
                         "the 5 px gate while keeping every sphere on screen.")
parser.add_argument("--nudge-mm", type=float, default=0.0,
                    help="--place-mount nudge: translation along the optical X axis, mm.")
parser.add_argument("--duration", type=float, default=300.0,
                    help="Seconds to keep the live window up (0 = until 'q' is pressed).")
parser.add_argument("--no-window", action="store_true",
                    help="Skip the live window; run the measurements and exit.")
parser.add_argument(
    "--viewer",
    choices=["auto", "cv2", "mpl", "none"],
    default="auto",
    help="Live-view backend. 'auto' picks cv2 when its build has a GUI and falls back to "
         "matplotlib/TkAgg otherwise. This venv carries opencv-python-headless over "
         "opencv-python, so cv2 reports GUI:NONE and 'auto' resolves to 'mpl' -- which "
         "needs no dependency surgery and so does not break isaacsim_core's headless pin.",
)
parser.add_argument("--keep-housing", action="store_true",
                    help="Do NOT hide the ZED housing visual (shows the ~45%% occlusion).")
parser.add_argument("--cam-width", type=int, default=320)
parser.add_argument("--cam-height", type=int, default=240)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import isaaclab.utils.math as math_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import Camera, CameraCfg  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from pxr import UsdGeom  # noqa: E402

from isaac_so_arm101.robots.dual_piper import DUAL_PIPER_CFG  # noqa: E402

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


# ---------------------------------------------------------------------------
# Constants. Literals on purpose -- see the module docstring.
# ---------------------------------------------------------------------------

ENV_NS = "/World/envs/env_0"
ROBOT_PATH = f"{ENV_NS}/Robot"
LINK6_PATH = f"{ROBOT_PATH}/left_link6"
CAMERA_PATH = f"{LINK6_PATH}/wrist_cam"
HOUSING_LINK = "left_zed_camera_center"

# Candidate T_link6_optical. Quats are wxyz in the ROS optical convention
# (+Z out of the lens, +X image-right, +Y image-down).
#   urdf     what dual_piper.urdf's fixed-joint chain composes to AFTER the 2026-08-14
#            fix that restored the -1.5708 pitch on left_zed_mount_joint. This is the
#            correct mount and the default.
#   preflip  what the chain composed to BEFORE that fix. Kept only so the bug can be
#            reproduced on demand; it aims the lens ~90 deg off the approach axis.
MOUNTS = {
    "urdf": ((-0.08374, 0.001113, 0.035), (0.92388, 0.0, 0.0, -0.382683)),
    "preflip": ((-0.079498, 0.005355, 0.061), (0.653282, -0.653282, 0.270597, -0.270597)),
}

# Two mounts, normally the same object.
#   SPAWN  the transform written onto the camera prim -- where the lens ACTUALLY is.
#   PLACE  the transform the spheres are positioned through -- where the test BELIEVES
#          the lens is, and what CHECK 5's predicted pixel is implicitly derived from.
# When these agree (the default) the placement->projection loop closes for whatever mount
# it is handed, correct or not, which is exactly why a wrong mount can still score
# sub-pixel here. Splitting them injects a known geometric error and is the only way this
# script can demonstrate that its gates fire on one. See CONTROL_MODE below.
PLACE_MOUNT_NAME = args_cli.place_mount or args_cli.mount
SPAWN_MOUNT_NAME = args_cli.mount
CONTROL_MODE = PLACE_MOUNT_NAME != SPAWN_MOUNT_NAME

OPTICAL_OFFSET_POS, OPTICAL_OFFSET_QUAT = MOUNTS[SPAWN_MOUNT_NAME]


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])


def _quat_to_mat(q):
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


if PLACE_MOUNT_NAME == "nudge" and args_cli.nudge_deg == 0.0 and args_cli.nudge_mm == 0.0:
    parser.error("--place-mount nudge with --nudge-deg 0 --nudge-mm 0 injects no error, "
                 "so the control has nothing to detect and would report CONTROL FAILED. "
                 "Pass a non-zero --nudge-deg/--nudge-mm, or drop --place-mount for a "
                 "normal run.")

if PLACE_MOUNT_NAME == "nudge":
    # Derived from whichever mount was spawned, so the control measures the gates rather
    # than the urdf-vs-preflip distance. Rotation about optical Y moves the image
    # horizontally; the translation is along optical X, expressed back in link6 frame.
    _bp, _bq = np.array(MOUNTS[SPAWN_MOUNT_NAME][0]), np.array(MOUNTS[SPAWN_MOUNT_NAME][1])
    _half = math.radians(args_cli.nudge_deg) / 2.0
    _dq = np.array([math.cos(_half), 0.0, math.sin(_half), 0.0])
    PLACE_OFFSET_QUAT = tuple(_quat_mul(_bq, _dq))
    PLACE_OFFSET_POS = tuple(_bp + _quat_to_mat(_bq)[:, 0] * (args_cli.nudge_mm * 1e-3))
else:
    PLACE_OFFSET_POS, PLACE_OFFSET_QUAT = MOUNTS[PLACE_MOUNT_NAME]

# ZED lens values (docs/camera_integration.md sec.3). The vertical aperture is
# conformed to the render aspect so the pixels are square by construction -- Camera
# reports fy = fx unconditionally, so if this is left alone the reported intrinsics
# stop describing the rendered image.
FOCAL_LENGTH = 7.34
HORIZONTAL_APERTURE = 20.955
VERTICAL_APERTURE = HORIZONTAL_APERTURE * args_cli.cam_height / args_cli.cam_width

SPHERE_RADIUS = 0.03
PARKED_POS = (0.0, 0.0, -50.0)

# (key, label, rgb, position in the OPTICAL frame: +Z forward, +X right, +Y down)
SPHERES = [
    ("S1", "red", (1.0, 0.0, 0.0), (0.00, 0.00, 0.40)),
    ("S2", "green", (0.0, 1.0, 0.0), (0.15, -0.12, 0.60)),
    ("S3", "blue", (0.0, 0.0, 1.0), (-0.15, -0.12, 0.80)),
    ("S4", "yellow", (1.0, 1.0, 0.0), (0.30, 0.12, 0.60)),
    ("S5", "magenta", (1.0, 0.0, 1.0), (-0.30, 0.12, 0.60)),
    ("S6", "white", (1.0, 1.0, 1.0), (0.00, 0.00, -0.40)),  # BEHIND -- must not appear
]
VISIBLE = [s for s in SPHERES if s[3][2] > 0.0]
BEHIND = [s for s in SPHERES if s[3][2] <= 0.0]

PIXEL_GATE = 5.0   # px
DEPTH_GATE = 0.01  # m


# ---------------------------------------------------------------------------
# Scene: ground, dome light, one dual Piper, six visual-only spheres.
# The camera prim is spawned separately so it gets a concrete path rather than
# going through the env-regex clone machinery.
# ---------------------------------------------------------------------------


@configclass
class StaticDepthSceneCfg(InteractiveSceneCfg):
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


scene_cfg = StaticDepthSceneCfg(num_envs=1, env_spacing=4.0)

# Spheres: VISUAL ONLY. `collision_props` is omitted entirely so no CollisionAPI is
# ever applied; kinematic_enabled + disable_gravity mean they cannot fall or be pushed.
# Spawned parked far underground and repositioned by computation later.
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

# The sensor attaches to the ALREADY-SPAWNED prim (spawn=None) with an IDENTITY offset.
# This is the whole point: the mount transform lives on the prim, set directly, and is
# never routed through CameraCfg.offset -> Camera pose-readback, which is the path that
# produced the 344.6 mm / 78.4 deg disagreement.
#
# NOT part of scene_cfg: Camera.__init__ asserts the prim already exists (camera.py:139),
# and InteractiveScene builds its sensors during its own __init__ -- before the robot
# prims that the camera hangs off exist. So this is built standalone AFTER the scene and
# AFTER spawn_wrist_camera(), the pattern from IsaacLab's own
# scripts/tutorials/04_sensors/run_usd_camera.py. It is driven by cam.update() in grab().
WRIST_CAM_CFG = CameraCfg(
    prim_path=CAMERA_PATH,
    update_period=0.0,
    width=args_cli.cam_width,
    height=args_cli.cam_height,
    data_types=["rgb", "distance_to_image_plane"],
    # Without this, Camera._update_poses is only reached from Camera.reset(), which
    # sim.reset() never calls, and data.pos_w stays at the zeros _create_buffers left.
    # We do not place anything through pos_w, but CHECK 2 reports it, so it must be live.
    update_latest_camera_pose=True,
    spawn=None,
    offset=CameraCfg.OffsetCfg(
        pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="ros"
    ),
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def banner(n: int, title: str) -> None:
    print("\n" + "=" * 78)
    print(f"CHECK {n} — {title}")
    print("=" * 78, flush=True)


FAILURES: list[str] = []
GATE_FIRINGS: list[str] = []
NOTES: list[str] = []


def fail(msg: str) -> None:
    """A problem in ANY mode -- the harness itself is broken or the scene is unusable.
    Distinct from gate(): these never invert under --place-mount."""
    FAILURES.append(msg)
    print(f"  ** PROBLEM: {msg}", flush=True)


def gate(msg: str) -> None:
    """A CHECK 5 gate fired on a sphere. In a normal run that is a problem; in control
    mode (--place-mount != --mount) it is the REQUIRED outcome, so the label changes and
    the summary decides the verdict rather than the count."""
    GATE_FIRINGS.append(msg)
    tag = "EXPECTED (control)" if CONTROL_MODE else "PROBLEM"
    print(f"  ** {tag}: {msg}", flush=True)


def note(msg: str) -> None:
    """Expected-but-noteworthy. Reported, but does not fail the run."""
    NOTES.append(msg)
    print(f"  -- NOTE: {msg}", flush=True)


def hide_zed_housing(stage) -> None:
    """Make the ZED housing box invisible. Collisions are never touched."""
    hidden, collisions = [], []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if HOUSING_LINK not in path:
            continue
        if path.endswith("/collisions"):
            collisions.append(path)
        elif path.endswith("/visuals") and prim.IsA(UsdGeom.Imageable):
            if not args_cli.keep_housing:
                UsdGeom.Imageable(prim).MakeInvisible()
            hidden.append(path)
    if args_cli.keep_housing:
        print("  --keep-housing: housing left VISIBLE; it will fill ~45% of the view.")
    for path in hidden:
        print(f"  {'FOUND (visible)' if args_cli.keep_housing else 'hidden '}  {path}")
    for path in collisions:
        print(f"  kept (collision, untouched)  {path}")
    if not hidden:
        print(f"  <no '/visuals' Xform under {HOUSING_LINK} — nothing hidden>")


def spawn_wrist_camera() -> np.ndarray:
    """Spawn the plain USD Camera prim under left_link6 at the directly-set transform."""
    q_ros = torch.tensor([OPTICAL_OFFSET_QUAT], dtype=torch.float64)
    q_gl = math_utils.convert_camera_frame_orientation_convention(
        q_ros, origin="ros", target="opengl"
    )[0].numpy()
    cam_cfg = sim_utils.PinholeCameraCfg(
        focal_length=FOCAL_LENGTH,
        horizontal_aperture=HORIZONTAL_APERTURE,
        vertical_aperture=VERTICAL_APERTURE,
        clipping_range=(0.01, 20.0),
        lock_camera=True,
    )
    cam_cfg.func(
        CAMERA_PATH,
        cam_cfg,
        translation=tuple(float(v) for v in OPTICAL_OFFSET_POS),
        orientation=tuple(float(v) for v in q_gl),
    )
    return q_gl


def usd_world_pose(stage, path: str) -> tuple[np.ndarray, np.ndarray]:
    """(translation, wxyz quat) of a prim's world transform straight off the USD stage."""
    m = UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(0)
    t = np.array(m.ExtractTranslation(), dtype=np.float64)
    q = m.ExtractRotationQuat()
    imag = q.GetImaginary()
    return t, np.array([q.GetReal(), imag[0], imag[1], imag[2]], dtype=np.float64)


def quat_angle_deg(qa: np.ndarray, qb: np.ndarray) -> float:
    """Absolute angle between two wxyz quaternions, sign-insensitive."""
    qa = qa / np.linalg.norm(qa)
    qb = qb / np.linalg.norm(qb)
    return math.degrees(2.0 * math.acos(min(1.0, abs(float(np.dot(qa, qb))))))


def compare(label: str, p: np.ndarray, q: np.ndarray,
            p_ref: np.ndarray, q_ref: np.ndarray) -> tuple[float, float]:
    d_mm = float(np.linalg.norm(p - p_ref) * 1e3)
    d_deg = quat_angle_deg(q, q_ref)
    print(f"  {label:34s} pos {np.round(p, 6)}")
    print(f"  {'':34s} quat {np.round(q, 6)}")
    print(f"  {'':34s} delta vs reference: {d_mm:.4f} mm, {d_deg:.4f} deg")
    return d_mm, d_deg


def sphere_masks(rgb: np.ndarray) -> dict:
    """Largest connected blob per sphere colour. Hue-direction matching, so shading
    and the blown-out dome background cannot be mistaken for a saturated colour."""
    f = rgb.astype(np.float32) / 255.0
    mx = f.max(axis=2)
    mn = f.min(axis=2)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    norm = np.linalg.norm(f, axis=2, keepdims=True)
    unit = f / np.maximum(norm, 1e-6)

    out = {}
    for _key, label, colour, _p in SPHERES:
        if label == "white":
            continue  # white is not separable from the background by hue; see CHECK 5
        d = np.array(colour, dtype=np.float32)
        d /= np.linalg.norm(d)
        aligned = (unit * d).sum(axis=2)
        mask = ((aligned > 0.95) & (sat > 0.25) & (mx > 0.15)).astype(np.uint8)
        if cv2 is None:
            ys, xs = np.nonzero(mask)
            # +0.5: index mean -> pixel-centre coords. See HANDOFF_P2_closeout_2026-08-30.md §1.
            out[label] = (None if len(xs) == 0
                          else (float(xs.mean()) + 0.5, float(ys.mean()) + 0.5),
                          int(mask.sum()))
            continue
        n, _lab, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n <= 1:
            out[label] = (None, 0)
            continue
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        # +0.5: cv2 centroids are index-based too (verified bit-identical to the nonzero
        # index mean). See HANDOFF_P2_closeout_2026-08-30.md §1.
        out[label] = ((float(cent[i][0]) + 0.5, float(cent[i][1]) + 0.5),
                      int(stats[i, cv2.CC_STAT_AREA]))
    return out


def churn(rgb_a, depth_a, rgb_b, depth_b) -> tuple[int, int, int, int, int]:
    """How much two frames differ. (rgb_px, rgb_max, depth_appeared, depth_moved, depth_px)"""
    diff = np.abs(rgb_a.astype(np.int16) - rgb_b.astype(np.int16)).max(axis=2)
    rgb_px = int((diff > 8).sum())
    fin_a = np.isfinite(depth_a) & (depth_a > 0)
    fin_b = np.isfinite(depth_b) & (depth_b > 0)
    appeared = int((fin_a & ~fin_b).sum())
    both = fin_a & fin_b
    moved = int((np.abs(depth_a[both] - depth_b[both]) > 1e-3).sum()) if both.any() else 0
    return rgb_px, int(diff.max()), appeared, moved, appeared + moved


def cv2_has_gui() -> bool:
    """Can this cv2 build actually open a window? headless wheels report 'GUI: NONE'."""
    if cv2 is None:
        return False
    for line in cv2.getBuildInformation().splitlines():
        if line.strip().startswith("GUI:"):
            return "NONE" not in line.upper()
    return False


def colorize_depth(depth: np.ndarray) -> np.ndarray:
    """Colorized depth for display. Infinite/non-finite pixels render black.

    Channel order is cv2's BGR when cv2 is present, so callers that hand this to a
    non-cv2 display must reverse the last axis.
    """
    finite = np.isfinite(depth) & (depth > 0)
    vis = np.zeros(depth.shape, dtype=np.uint8)
    if finite.any():
        lo = float(np.percentile(depth[finite], 2))
        hi = float(np.percentile(depth[finite], 98))
        if hi - lo < 1e-6:
            hi = lo + 1e-6
        scaled = np.clip((depth - lo) / (hi - lo), 0.0, 1.0)
        vis = (scaled * 255).astype(np.uint8)
    vis[~finite] = 0
    if cv2 is None:
        return np.dstack([vis] * 3)
    out = cv2.applyColorMap(vis, cv2.COLORMAP_TURBO)
    out[~finite] = (0, 0, 0)
    return out


def grab(cam: Camera, sim) -> tuple[np.ndarray, np.ndarray]:
    """Render one frame and return (rgb uint8 HxWx3, depth float32 HxW)."""
    sim.render()
    cam.update(sim.get_physics_dt(), force_recompute=True)
    rgb = cam.data.output["rgb"][0, ..., :3].detach().cpu().numpy().astype(np.uint8)
    d = cam.data.output["distance_to_image_plane"][0].detach().cpu().numpy()
    return rgb, np.squeeze(d).astype(np.float32)


# ---------------------------------------------------------------------------
# Live view. Two backends, same loop shape: grab a frame, show RGB and colorized
# depth side by side, quit on 'q' or when the window closes. The scene is static,
# so the loop only ever calls sim.render() -- it never steps dynamics.
# ---------------------------------------------------------------------------


def _live_header(backend: str) -> float:
    print("=" * 78)
    print(f"LIVE VIEW ({backend}) — focus a window and press 'q' (or Ctrl-C here) to stop.")
    print(f"  duration limit: "
          f"{'none' if args_cli.duration <= 0 else f'{args_cli.duration:.0f}s'}")
    print("=" * 78, flush=True)
    return time.time()


def _expired(t0: float) -> bool:
    if args_cli.duration > 0 and time.time() - t0 > args_cli.duration:
        print("duration reached")
        return True
    return False


def live_view_cv2(cam: Camera, sim) -> None:
    t0 = _live_header("cv2")
    try:
        while simulation_app.is_running() and not _expired(t0):
            rgb, depth = grab(cam, sim)
            cv2.imshow("wrist RGB", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            cv2.imshow("wrist depth", colorize_depth(depth))
            if (cv2.waitKey(30) & 0xFF) == ord("q"):
                print("closed by user")
                break
    except cv2.error as exc:
        print(f"cv2 display unavailable ({exc}); re-run with --no-window on a headless box.")
    finally:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


def live_view_mpl(cam: Camera, sim, overlay: list) -> None:
    """TkAgg live view: RGB with the predicted sphere pixels overlaid, plus depth in
    metres with a colourbar. `overlay` is (label, u_pred, v_pred, colour) per sphere.

    Forced to TkAgg explicitly: Kit sets MPLBACKEND in some configurations, and a
    non-interactive backend here would draw to nothing and look like a hung window.
    """
    import matplotlib
    matplotlib.use("TkAgg", force=True)
    import matplotlib.pyplot as plt

    rgb, depth = grab(cam, sim)
    finite = np.isfinite(depth) & (depth > 0)
    # Fixed colour limits from the first frame. The scene is static, so per-frame
    # autoscaling would only make the colourbar twitch on render noise.
    lo = float(np.percentile(depth[finite], 2)) if finite.any() else 0.0
    hi = float(np.percentile(depth[finite], 98)) if finite.any() else 1.0
    if hi - lo < 1e-6:
        hi = lo + 1e-6

    plt.ion()
    fig, (ax_rgb, ax_d) = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.canvas.manager.set_window_title("wrist camera — RGB | depth")

    im_rgb = ax_rgb.imshow(rgb)
    ax_rgb.set_title("RGB  (+ = predicted sphere pixel)")
    for label, u, v, colour in overlay:
        ax_rgb.plot(u, v, marker="+", markersize=11, markeredgewidth=1.6,
                    color=colour, linestyle="none")
        ax_rgb.annotate(label, (u, v), textcoords="offset points", xytext=(6, 5),
                        fontsize=7, color=colour)

    # .copy() first: matplotlib 3.9+ refuses in-place edits to a registered colormap.
    cmap = matplotlib.colormaps["turbo"].copy()
    cmap.set_bad(color="black")
    im_d = ax_d.imshow(np.where(finite, depth, np.nan), cmap=cmap, vmin=lo, vmax=hi)
    ax_d.set_title("depth")
    fig.colorbar(im_d, ax=ax_d, label="metres  (black = no return)")
    for ax in (ax_rgb, ax_d):
        ax.set_xticks([])
        ax.set_yticks([])

    state = {"stop": False}

    def on_key(event):
        if event.key in ("q", "escape"):
            state["stop"] = True

    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("close_event", lambda _e: state.update(stop=True))
    fig.tight_layout()

    t0 = _live_header("matplotlib/TkAgg")
    print(f"  depth colour scale fixed to {lo:.3f} .. {hi:.3f} m from the first frame")
    n = 0
    try:
        while simulation_app.is_running() and not state["stop"] and not _expired(t0):
            rgb, depth = grab(cam, sim)
            finite = np.isfinite(depth) & (depth > 0)
            im_rgb.set_data(rgb)
            im_d.set_data(np.where(finite, depth, np.nan))
            n += 1
            ax_d.set_title(f"depth — frame {n}, {100*finite.mean():.1f}% with a return")
            fig.canvas.draw_idle()
            fig.canvas.flush_events()
            plt.pause(0.03)
        if state["stop"]:
            print("closed by user")
    except KeyboardInterrupt:
        print("interrupted")
    finally:
        plt.close(fig)


def run_live_view(cam: Camera, sim, overlay: list) -> None:
    choice = args_cli.viewer
    if choice == "auto":
        choice = "cv2" if cv2_has_gui() else ("mpl" if not args_cli.no_window else "none")
        if choice == "mpl":
            print("cv2 build reports GUI:NONE — using the matplotlib/TkAgg viewer.")
    if choice == "none":
        return
    if choice == "cv2":
        if not cv2_has_gui():
            print("--viewer cv2 requested but this cv2 build has no GUI; nothing shown.")
            return
        live_view_cv2(cam, sim)
        return
    live_view_mpl(cam, sim, overlay)


# ---------------------------------------------------------------------------


def main() -> None:
    sim = SimulationContext(SimulationCfg(dt=1.0 / 60.0, device=args_cli.device))
    scene = InteractiveScene(scene_cfg)
    stage = sim.stage

    print("=" * 78)
    print("STATIC-ARM DEPTH TEST — live RGB + depth window")
    print("=" * 78, flush=True)

    banner(0, "scene setup")
    # Must happen before sim.reset(): editing prims under the robot once the PhysX
    # views exist triggers a resync that nulls the articulation view.
    hide_zed_housing(stage)
    q_gl = spawn_wrist_camera()
    print(f"  camera prim   {CAMERA_PATH}")
    print(f"  spawn mount   --mount {SPAWN_MOUNT_NAME}   (where the lens actually is)")
    print(f"  offset pos    {OPTICAL_OFFSET_POS}")
    print(f"  offset quat   {OPTICAL_OFFSET_QUAT}  (wxyz, ROS)")
    print(f"  prim carries  {tuple(round(float(v), 6) for v in q_gl)}  (wxyz, OpenGL)")
    if CONTROL_MODE:
        print(f"\n  ** NEGATIVE CONTROL — spheres placed through --place-mount "
              f"{PLACE_MOUNT_NAME}")
        print(f"     place pos  {PLACE_OFFSET_POS}")
        print(f"     place quat {PLACE_OFFSET_QUAT}  (wxyz, ROS)")
        print( "     the geometry is deliberately inconsistent; CHECK 5's gates are "
               "REQUIRED to fire.")
    else:
        print(f"  place mount   {PLACE_MOUNT_NAME}  (same as spawn — normal run, not a "
              f"control)")

    # Standalone, after the prim exists and before sim.reset() initialises it.
    cam = Camera(cfg=WRIST_CAM_CFG)

    sim.reset()

    robot = scene["robot"]

    # Static arms: set the joint state once and settle briefly so PhysX and the USD
    # stage agree on where the links are. No trajectory, no dynamics beyond this.
    q0 = robot.data.default_joint_pos.clone()
    robot.write_joint_state_to_sim(q0, torch.zeros_like(q0))
    for _ in range(12):
        robot.set_joint_position_target(q0)
        robot.write_data_to_sim()
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())

    # The camera is standalone, so scene.update() does not drive it. Populate its
    # buffers once here or CHECK 2 reads the zeros _create_buffers left behind.
    sim.render()
    cam.update(sim.get_physics_dt(), force_recompute=True)

    # -----------------------------------------------------------------------
    banner(1, "T_world_optical — composed ONCE, from the directly-set mount")
    # -----------------------------------------------------------------------
    bid = robot.body_names.index("left_link6")
    link_p = robot.data.body_pos_w[:, bid, :]
    link_q = robot.data.body_quat_w[:, bid, :]
    def compose(pos, quat):
        off_p = torch.tensor([pos], device=link_p.device, dtype=link_p.dtype)
        off_q = torch.tensor([quat], device=link_p.device, dtype=link_p.dtype)
        p_t, q_t = math_utils.combine_frame_transforms(link_p, link_q, off_p, off_q)
        return (p_t[0].double().cpu().numpy(),
                q_t[0].double().cpu().numpy(),
                math_utils.matrix_from_quat(q_t)[0].double().cpu().numpy())

    # SPAWN: where the lens actually is. CHECK 2's reference and, in control mode, the
    # truth the render is checked against.
    CAM_P, CAM_Q, R_OPT = compose(OPTICAL_OFFSET_POS, OPTICAL_OFFSET_QUAT)
    # PLACE: what the spheres are positioned through. Identical unless --place-mount.
    PLACE_P, PLACE_Q, R_PLACE = compose(PLACE_OFFSET_POS, PLACE_OFFSET_QUAT)

    print(f"  link6 pos_w (PhysX)   {np.round(link_p[0].double().cpu().numpy(), 6)}")
    print(f"  link6 quat_w (PhysX)  {np.round(link_q[0].double().cpu().numpy(), 6)}")
    print(f"  T_world_optical pos   {np.round(CAM_P, 6)}   (spawn: {SPAWN_MOUNT_NAME})")
    print(f"  T_world_optical quat  {np.round(CAM_Q, 6)}  (wxyz, ROS)")
    if CONTROL_MODE:
        inj_mm = float(np.linalg.norm(PLACE_P - CAM_P) * 1e3)
        inj_deg = quat_angle_deg(PLACE_Q, CAM_Q)
        print(f"\n  T_world_place  pos    {np.round(PLACE_P, 6)}   "
              f"(place: {PLACE_MOUNT_NAME})")
        print(f"  T_world_place  quat   {np.round(PLACE_Q, 6)}  (wxyz, ROS)")
        print(f"  ** INJECTED ERROR: {inj_mm:.4f} mm, {inj_deg:.4f} deg — spheres are "
              f"placed this far")
        print( "     from where the lens is looking. CHECK 5 must not survive it.")
    else:
        print("  every sphere world position below is derived from this and nothing else")

    # -----------------------------------------------------------------------
    banner(2, "pose sanity — does the renderer key off this same transform?")
    # -----------------------------------------------------------------------
    print("  reference = the CHECK 1 composition above\n")

    usd_p, usd_q_gl = usd_world_pose(stage, CAMERA_PATH)
    usd_q_ros = math_utils.convert_camera_frame_orientation_convention(
        torch.from_numpy(usd_q_gl[None, :]).double(), origin="opengl", target="ros"
    )[0].numpy()
    d_usd_mm, d_usd_deg = compare("USD prim world transform", usd_p, usd_q_ros, CAM_P, CAM_Q)

    sens_p = cam.data.pos_w[0].double().cpu().numpy()
    sens_q = cam.data.quat_w_ros[0].double().cpu().numpy()
    d_sen_mm, d_sen_deg = compare("Camera.data (sensor readback)", sens_p, sens_q, CAM_P, CAM_Q)

    # Do the two readback paths agree with EACH OTHER? Camera._update_poses reads the
    # camera prim through an XformPrimView, i.e. the same USD stage source, so they
    # should be identical. If they are, there is one readback, not two.
    same_mm = float(np.linalg.norm(usd_p - sens_p) * 1e3)
    same_deg = quat_angle_deg(usd_q_ros, sens_q)
    print(f"\n  USD vs sensor readback: {same_mm:.4f} mm, {same_deg:.4f} deg")

    if d_usd_mm <= 1.0 and d_usd_deg <= 0.1:
        print("  OK — USD prim, sensor readback and the composed mount all agree "
              "to <1 mm / <0.1 deg")
    elif same_mm <= 1.0 and same_deg <= 0.1:
        # Both readbacks agree with each other and both differ from PhysX. That is the
        # stale-USD signature: PhysX writes link poses to Fabric, the USD stage keeps
        # link6 at its rest pose, and the camera prim (a USD child of link6) inherits
        # it. It does NOT mean the renderer is mispointed -- RTX renders from Fabric.
        # CHECK 5 is the arbiter: spheres are placed through the PhysX composition, so
        # if they land on their predicted pixels, the renderer is at the PhysX pose and
        # these two readbacks are simply stale.
        note(f"both readbacks agree with each other ({same_mm:.4f} mm) but differ from "
             f"the PhysX composition by {d_usd_mm:.4f} mm / {d_usd_deg:.4f} deg — the "
             f"stale-USD-stage signature. Do NOT place anything through Camera.data."
             f"pos_w. CHECK 5 decides which pose the renderer actually uses.")
    else:
        fail(f"USD prim ({d_usd_mm:.4f} mm) and sensor ({d_sen_mm:.4f} mm) disagree with "
             f"the composed mount AND with each other ({same_mm:.4f} mm) — unexplained")

    # -----------------------------------------------------------------------
    banner(3, "intrinsics, read back off the live sensor")
    # -----------------------------------------------------------------------
    K = cam.data.intrinsic_matrices[0].double().cpu().numpy()
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    for r in K:
        print("    " + "  ".join(f"{v:9.4f}" for v in r))
    print(f"  fx {fx:.4f}  fy {fy:.4f}  cx {cx:.4f}  cy {cy:.4f}")
    print(f"  horizontal half-FOV {math.degrees(math.atan(args_cli.cam_width / (2*fx))):.4f} deg")
    print(f"  vertical   half-FOV {math.degrees(math.atan(args_cli.cam_height / (2*fy))):.4f} deg")
    if abs(fx - fy) > 1e-3:
        fail(f"fx != fy ({fx:.4f} vs {fy:.4f}) — pixels are not square")

    # -----------------------------------------------------------------------
    banner(4, "sphere placement — optical -> world, computed once")
    # -----------------------------------------------------------------------
    world_of = {}
    for key, label, _colour, p_opt in SPHERES:
        # Through the PLACE mount. Identical to the spawn mount unless --place-mount.
        p_w = PLACE_P + R_PLACE @ np.array(p_opt, dtype=np.float64)
        world_of[label] = p_w
        obj = scene[key]
        st = obj.data.default_root_state.clone()
        st[:, 0:3] = torch.tensor(p_w, device=st.device, dtype=st.dtype)
        st[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=st.device, dtype=st.dtype)
        st[:, 7:] = 0.0
        obj.write_root_state_to_sim(st)
        print(f"  {label:8s} optical {np.round(p_opt, 4)} -> world {np.round(p_w, 6)}")
    scene.write_data_to_sim()
    sim.step()
    scene.update(sim.get_physics_dt())

    rgb, depth = grab(cam, sim)
    finite = int((np.isfinite(depth) & (depth > 0)).sum())
    total = depth.size
    print(f"\n  frame {rgb.shape[1]}x{rgb.shape[0]}  rgb mean {rgb.mean():.1f}  "
          f"max {int(rgb.max())}  finite depth {finite}/{total} ({100*finite/total:.1f}%)")

    # -----------------------------------------------------------------------
    banner(5, "predicted vs actual pixel, and depth vs true optical Z")
    # -----------------------------------------------------------------------
    print(f"  gates: |du|,|dv| <= {PIXEL_GATE} px, |dz| <= {DEPTH_GATE*100:.0f} cm\n")
    masks = sphere_masks(rgb)
    H, W = depth.shape

    if CONTROL_MODE:
        print("  control mode: 'pred' is derived from the PLACE mount (what the test "
              "asserts);\n  'truth' re-projects the sphere's world position through the "
              "SPAWN mount (where the\n  lens is). A correct renderer puts 'act' on "
              "'truth', not on 'pred'.\n")

    for _key, label, _colour, p_opt in VISIBLE:
        x, y, z = p_opt
        u_pred = fx * x / z + cx
        v_pred = fy * y / z + cy

        # Where this sphere should land given where the lens ACTUALLY is. In a normal
        # run this is algebraically the same as (u_pred, v_pred); in control mode the
        # gap between them IS the injected error, expressed in pixels.
        u_true = v_true = float("nan")
        z_true = float("nan")
        if CONTROL_MODE:
            p_cam = R_OPT.T @ (world_of[label] - CAM_P)
            z_true = float(p_cam[2])
            if z_true > 1e-6:
                u_true = fx * p_cam[0] / z_true + cx
                v_true = fy * p_cam[1] / z_true + cy

        found, area = masks.get(label, (None, 0))
        if found is None:
            gate(f"{label} not found in the render (predicted {u_pred:.1f}, {v_pred:.1f})")
            if CONTROL_MODE:
                where = (f"truth ({u_true:.1f}, {v_true:.1f})" if np.isfinite(u_true)
                         else f"BEHIND the spawn lens, optical z {z_true:.3f} m")
                print(f"  {'':8s} spawn-mount truth: {where}")
            continue
        u_act, v_act = found
        du, dv = abs(u_act - u_pred), abs(v_act - v_pred)

        # Depth reads the sphere's near SURFACE, not its centre. The nearest surface
        # point along the ray to the centre is SPHERE_RADIUS closer than the centre.
        rng = math.sqrt(x * x + y * y + z * z)
        z_surface = z * (1.0 - SPHERE_RADIUS / rng)
        ui, vi = int(round(u_act)), int(round(v_act))
        z_meas = float(depth[vi, ui]) if (0 <= vi < H and 0 <= ui < W) else float("nan")
        dz = abs(z_meas - z_surface) if np.isfinite(z_meas) else float("nan")

        flags = []
        if du > PIXEL_GATE or dv > PIXEL_GATE:
            flags.append("PIXEL")
        if not np.isfinite(dz) or dz > DEPTH_GATE:
            flags.append("DEPTH")
        tag = ("  <== " + "+".join(flags)) if flags else ""
        print(f"  {label:8s} pred ({u_pred:7.2f},{v_pred:7.2f})  "
              f"act ({u_act:7.2f},{v_act:7.2f})  du {du:6.2f} dv {dv:6.2f}  "
              f"area {area:5d} px")
        print(f"  {'':8s} depth meas {z_meas:.4f} m  expected surface {z_surface:.4f} m  "
              f"dz {dz*100 if np.isfinite(dz) else float('nan'):.2f} cm{tag}")
        if CONTROL_MODE and np.isfinite(u_true):
            du_t, dv_t = abs(u_act - u_true), abs(v_act - v_true)
            verdict = "renderer OK" if max(du_t, dv_t) <= PIXEL_GATE else "UNEXPLAINED"
            print(f"  {'':8s} truth ({u_true:7.2f},{v_true:7.2f})  "
                  f"du {du_t:6.2f} dv {dv_t:6.2f}  <== {verdict}")
            if max(du_t, dv_t) > PIXEL_GATE:
                fail(f"{label} matches NEITHER mount (pred {du:.2f}/{dv:.2f} px, "
                     f"truth {du_t:.2f}/{dv_t:.2f} px) — the injected error is not the "
                     f"only thing wrong")
        if flags:
            gate(f"{label} outside gates (du {du:.2f}, dv {dv:.2f}, "
                 f"dz {dz*100 if np.isfinite(dz) else float('nan'):.2f} cm)")

    # -----------------------------------------------------------------------
    banner(6, "the sphere behind the lens must not appear")
    # -----------------------------------------------------------------------
    # Hue masking cannot separate white from the dome background, so this is done by
    # differencing: render with the sphere in place, then parked, and compare.
    if CONTROL_MODE:
        # "Behind" is defined in the PLACE frame. Split the mounts and the sphere can sit
        # legitimately in FRONT of the spawn lens, so its appearing proves nothing either
        # way. Report the numbers, but do not let this check reach the verdict.
        p_cam_behind = R_OPT.T @ (world_of[BEHIND[0][1]] - CAM_P)
        print(f"  control mode: the 'behind' sphere is at optical z {p_cam_behind[2]:+.3f} m "
              f"in the SPAWN frame\n  (it is behind the PLACE frame by construction). "
              f"This check is informational here.\n")
    for key, label, _colour, p_opt in BEHIND:
        obj = scene[key]
        st = obj.data.default_root_state.clone()

        def park_step_grab(pos):
            """One write + step + render cycle. The A/A control and the A/B test must
            run the IDENTICAL cycle: the arms are held by position targets, so each
            sim.step() leaves sub-millimetre residual motion that moves depth along
            every geometry edge. A control without the step would understate the floor
            and make that motion look like the sphere."""
            st[:, 0:3] = torch.tensor(pos, device=st.device, dtype=st.dtype)
            st[:, 7:] = 0.0
            obj.write_root_state_to_sim(st)
            robot.set_joint_position_target(q0)
            robot.write_data_to_sim()
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim.get_physics_dt())
            return grab(cam, sim)

        # A/A control FIRST: the same cycle twice, with the sphere parked both times.
        # Whatever churn this produces is the noise floor the A/B result must beat.
        rgb_a1, depth_a1 = park_step_grab(PARKED_POS)
        rgb_a2, depth_a2 = park_step_grab(PARKED_POS)
        n_rgb, n_max, n_app, n_mov, n_depth = churn(rgb_a1, depth_a1, rgb_a2, depth_a2)
        print(f"  A/A control (parked both times, identical scene):")
        print(f"    RGB   changed {n_rgb} px, max delta {n_max}/255")
        print(f"    DEPTH newly-occupied {n_app} px, moved {n_mov} px -> {n_depth} px\n")

        rgb_in, depth_in = park_step_grab(world_of[label])
        rgb_out, depth_out = park_step_grab(PARKED_POS)

        changed, max_d, appeared, moved, depth_changed = churn(
            rgb_in, depth_in, rgb_out, depth_out
        )
        print(f"  A/B test ({label} at optical {p_opt} vs parked at {PARKED_POS}):")
        print(f"    RGB   changed {changed} px ({100*changed/rgb_in[..., 0].size:.4f}%), "
              f"max delta {max_d}/255")
        print(f"    DEPTH newly-occupied {appeared} px, moved {moved} px "
              f"-> {depth_changed} px total")

        # Only depth churn clearly above the noise floor means real geometry entered the
        # frustum. Light bounced off something BEHIND the lens changes RGB but cannot
        # write depth, so RGB-only churn is indirect illumination, not a leak.
        margin = max(10, 3 * n_depth)
        print(f"    noise floor {n_depth} px -> threshold {margin} px")
        if depth_changed > margin and CONTROL_MODE:
            print(f"    (informational) {depth_changed} px entered DEPTH vs a {n_depth} px "
                  f"floor. Expected when the mounts are split — not counted as a problem.")
        elif depth_changed > margin:
            fail(f"the behind-camera sphere put {depth_changed} px into the DEPTH buffer "
                 f"vs a {n_depth} px noise floor — it is genuinely being rendered")
        elif changed > max(10, 3 * n_rgb):
            note(f"the behind-camera sphere does not enter the depth buffer beyond noise "
                 f"({depth_changed} px vs {n_depth} px floor) but changes {changed} RGB px "
                 f"(floor {n_rgb}) — indirect illumination on in-view geometry, which is "
                 f"correct RTX behaviour. An RGB-only check would misreport this.")
        else:
            print("    OK — the behind-camera sphere does not appear, in depth or RGB, "
                  "beyond the noise floor")
        # leave it parked for the live view

    # -----------------------------------------------------------------------
    banner(7, "exposure and depth coverage")
    # -----------------------------------------------------------------------
    rgb, depth = grab(cam, sim)
    finite_m = np.isfinite(depth) & (depth > 0)
    finite = int(finite_m.sum())
    frac_bg = 1.0 - finite / depth.size

    # Whole-frame mean is dominated by the dome background, which says nothing about
    # exposure. Judge exposure only on pixels that actually contain geometry.
    lum = rgb.max(axis=2)
    geo = lum[finite_m] if finite else np.array([], dtype=np.uint8)
    sat_geo = float((geo >= 250).mean()) if geo.size else float("nan")

    print(f"  whole frame  : rgb mean {rgb.mean():.1f}  min {int(rgb.min())}  "
          f"max {int(rgb.max())}   ({100*frac_bg:.1f}% is background, no geometry)")
    if geo.size:
        print(f"  geometry only: mean {geo.mean():.1f}  min {int(geo.min())}  "
              f"max {int(geo.max())}  saturated(>=250) {100*sat_geo:.2f}%")
    print(f"  finite depth {finite}/{depth.size} ({100*finite/depth.size:.1f}%)")
    if finite:
        print(f"  depth range {float(depth[finite_m].min()):.4f} .. "
              f"{float(depth[finite_m].max()):.4f} m")

    if geo.size and sat_geo > 0.20:
        fail(f"{100*sat_geo:.1f}% of geometry pixels are saturated (>=250) — the scene "
             f"is genuinely over-exposed. With the pose confirmed by CHECK 5 this is a "
             f"SEPARATE lighting bug, not a pose problem")
    elif geo.size:
        print(f"\n  OK — exposure is sane on geometry ({100*sat_geo:.2f}% saturated). "
              f"The high whole-frame mean is the dome background, which is expected for "
              f"a wrist camera aimed at open space.")
    if frac_bg > 0.999:
        fail("the frame contains essentially no geometry — the camera sees only background")

    # -----------------------------------------------------------------------
    print("\n" + "=" * 78)
    if CONTROL_MODE:
        print(f"SUMMARY — NEGATIVE CONTROL (spawn {SPAWN_MOUNT_NAME} / place "
              f"{PLACE_MOUNT_NAME})")
    else:
        print(f"SUMMARY — {len(FAILURES) + len(GATE_FIRINGS)} problem(s), "
              f"{len(NOTES)} note(s)")
    print("=" * 78)

    if CONTROL_MODE:
        # The verdict inverts. A control that comes back clean is the bad outcome: it
        # would mean CHECK 5 cannot see a mount error of this size, and every previous
        # PASS would be worth correspondingly less.
        for i, m in enumerate(GATE_FIRINGS, 1):
            print(f"  GATE FIRED {i}. {m}")
        for i, m in enumerate(FAILURES, 1):
            print(f"  PROBLEM    {i}. {m}")
        print()
        if not GATE_FIRINGS:
            print("  ** CONTROL FAILED — the gates did NOT fire on a deliberately broken")
            print("     mount. CHECK 5 cannot detect an error of this size, so a PASS from")
            print("     this test says nothing about whether the mount is correct.")
        elif FAILURES:
            print(f"  ** CONTROL INCONCLUSIVE — the gates fired ({len(GATE_FIRINGS)}), but")
            print(f"     {len(FAILURES)} sphere(s) matched neither mount, so something")
            print("     beyond the injected error is also wrong. Fix that first.")
        else:
            print(f"  CONTROL PASSED — the gates fired on {len(GATE_FIRINGS)} sphere(s) and")
            print("  every sphere that was found landed on the SPAWN-mount prediction.")
            print("  The renderer is correct; only the injected mount error is wrong, and")
            print("  CHECK 5 detected it. The gates have teeth.")
    else:
        for i, m in enumerate(FAILURES + GATE_FIRINGS, 1):
            print(f"  PROBLEM {i}. {m}")
        if not (FAILURES or GATE_FIRINGS):
            print("  no problems — the depth test passed")
    for i, m in enumerate(NOTES, 1):
        print(f"  NOTE    {i}. {m}")
    print(flush=True)

    # -----------------------------------------------------------------------
    # Live window. Static scene, so this is sim.render() only -- no dynamics.
    # -----------------------------------------------------------------------
    if args_cli.no_window:
        return

    # The predicted pixels from CHECK 5, drawn on the live RGB so the agreement is
    # visible and not only tabulated.
    overlay = [
        (label, fx * p[0] / p[2] + cx, fy * p[1] / p[2] + cy, colour)
        for _key, label, colour, p in VISIBLE
    ]
    run_live_view(cam, sim, overlay)


try:
    main()
except KeyboardInterrupt:
    print("\ninterrupted")
except Exception:
    traceback.print_exc()
finally:
    # simulation_app.close() routinely hangs for minutes holding GPU memory; everything
    # is flushed by this point, so exit hard.
    sys.stdout.flush()
    os._exit(0)
