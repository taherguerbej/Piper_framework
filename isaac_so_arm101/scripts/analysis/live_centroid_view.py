#!/usr/bin/env python3
"""LIVE wrist-camera view with the CENTROID drawn on the spheres, re-placed every cycle.

`live_camera_view.py` shows you the lens. This shows you what the P3.5 capture path
*computes* from what the lens sees, live, with the spheres moving to a new random
placement every `--period` seconds.

NOTHING IS WRITTEN TO DISK. No dataset, no npz, no manifest, no overlay PNGs, no report.
The ZED housing is hidden by setting a runtime `visible` attribute exactly as
`live_camera_view.py` does; `dual_piper.urdf` is not touched and `.../collisions` prims
are never modified, so physics stays bit-identical to training.

What is drawn on each frame
---------------------------
  white  +    the GROUND-TRUTH pixel: the sphere centre pushed through
              `geometry.project(p_cam, K)`, with `p_cam` composed from the PhysX link6
              pose at render time. Every sphere gets one.
  black  x    the MEASURED centroid of the red target, from `baseline_estimate`'s
              `detect_red_blob` -- the same detector the P3.5 run used, imported not
              copied, so its `+0.5` pixel-centre convention is the tested one.
  yellow o    the recovered 3-D point reprojected: `recover_point_cam` runs the core
              depth reduction and returns a point in the optical frame; this is where
              that point lands back on the image. Its gap from the white + is the
              round-trip error the gates measure.

The numbers under the image are the same quantities the run's manifest carries per
frame: range, bearing, the 3-D error in mm, and the core pixel count.

WHY ONLY THE RED SPHERE GETS A MEASURED CENTROID
------------------------------------------------
`detect_red_blob` is a single-red-blob detector by construction -- the "colour shortcut"
that the P3 dataset contract still carries as an OPEN item. Measuring five centroids at
once would need a new, untested detector, and inventing one here would mean the thing on
screen is no longer the thing the run used. The other spheres therefore carry the
ground-truth projection only; they are there to show the geometry moving. Their colours
(green/blue/cyan/magenta) all satisfy r <= max(g, b), so none of them can leak into the
red mask; the DETECTED-vs-ANALYTIC pixel count printed each cycle would show it if one did.

The arm is STATIC, held at the DUAL_PIPER_CFG defaults and settled once at startup. The
spheres move, the camera does not. That is deliberate: a re-settle costs 180 steps (3.0 s,
the >= 5 tau the P0.5 lesson requires) and would make the loop too slow to watch.

Run::

    env -u PYTHONPATH .venv/bin/python -u scripts/analysis/live_centroid_view.py
    env -u PYTHONPATH .venv/bin/python -u scripts/analysis/live_centroid_view.py --keep_housing

Keys in the image window:  SPACE = re-place now,  q / ESC = quit.
Scope: reads DUAL_PIPER_CFG, the vision env cfg and the perception package; writes nothing.
Trains nothing, touches no checkpoint, touches v5-R and v5-S not at all.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--spheres", type=int, default=5,
                    help="How many spheres. #1 is the RED target the detector finds; the "
                         "rest carry the ground-truth projection only.")
parser.add_argument("--period", type=float, default=1.5,
                    help="Seconds between re-placements. SPACE forces one immediately.")
parser.add_argument("--seed", type=int, default=20260831)
parser.add_argument("--mount", choices=["urdf", "preflip"], default="urdf",
                    help="link6->optical transform. 'urdf' is the real mount; 'preflip' "
                         "reproduces the pre-2026-08-14 bug (lens 90 deg off the approach axis).")
parser.add_argument("--keep_housing", action="store_true",
                    help="Do NOT hide the ZED housing -- shows the ~45%%-of-frame block that "
                         "collapsed run 1 of P3.5 to 86 CLEAR frames out of 300.")
parser.add_argument("--no_zed_body", action="store_true",
                    help="Do not draw the corrected ZED body marker on the wrist.")
parser.add_argument("--resolution", type=str, default=None, metavar="WxH",
                    help="SCREENING OVERRIDE. Run the capture path at this resolution instead "
                         "of the pinned labels.IMAGE_WIDTH/HEIGHT. The half-field stays "
                         "labels.HALF_FOV_DEG. This is the SENSOR resolution, not the on-screen "
                         "window -- use --viewport_width/--viewport_height for that. Nothing "
                         "pinned is edited; the live-K abort is checked at the overridden size.")
parser.add_argument("--viewport_width", type=int, default=640)
parser.add_argument("--viewport_height", type=int, default=480)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Only meaningful with a window on screen.
args_cli.headless = False
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import math  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import isaaclab.utils.math as math_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg, RigidObject, RigidObjectCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import Camera, CameraCfg  # noqa: E402
from isaaclab.sim import RenderCfg, SimulationCfg, SimulationContext  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from pxr import UsdGeom  # noqa: E402

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO / "scripts" / "vision"))

from isaac_so_arm101.perception import (  # noqa: E402
    baseline_estimate,
    geometry,
    labels,
    synthetic,
)
from isaac_so_arm101.robots.dual_piper import DUAL_PIPER_CFG  # noqa: E402
from isaac_so_arm101.training.dual_piper_vision_env_cfg import (  # noqa: E402
    CAMERA_HORIZONTAL_APERTURE,
    TARGET_MARKER_COLOR,
    TARGET_MARKER_RADIUS,
    URDF_OPTICAL_OFFSET_POS,
    URDF_OPTICAL_OFFSET_QUAT,
    _focal_length_for_half_fov,
)

# The frustum sampler is IMPORTED, not copied: the placements you watch are drawn from
# the same (distance x region) grid the P0.5 sweep and the P3 generator use.
import p3_generate_smoke_dataset as p3gen  # noqa: E402

ENV_NS = "/World/envs/env_0"
ROBOT_PATH = f"{ENV_NS}/Robot"
LINK6_PATH = f"{ROBOT_PATH}/left_link6"
CAM_PATH = f"{LINK6_PATH}/live_centroid_cam"
ZED_BODY_PATH = f"{LINK6_PATH}/zed_body_marker"
HOUSING_LINK = "left_zed_camera_center"

W, H = labels.IMAGE_WIDTH, labels.IMAGE_HEIGHT
if args_cli.resolution:
    W, H = (int(v) for v in args_cli.resolution.strip().lower().split("x"))
# Same reason as p3_isaac_replication: this script draws its placements through `p3gen`, whose
# frustum sampler reads its own module resolution for the vertical extent. Both must move.
p3gen.IMG_W, p3gen.IMG_H = W, H

HALF_FOV_DEG = labels.HALF_FOV_DEG
FOCAL_LENGTH = _focal_length_for_half_fov(HALF_FOV_DEG, CAMERA_HORIZONTAL_APERTURE)
RADIUS = TARGET_MARKER_RADIUS
DEPTH_ANNOTATOR = "distance_to_image_plane"   # NOT distance_to_camera: ray length is
                                              # larger by 1/cos(bearing), +56% at the corner.
CLIP_RANGE = (0.01, 20.0)

SETTLE_STEPS = 180        # 3.0 s at dt = 1/60, >= 5 tau (tau = k_d/k_p <= 0.583 s here)
SETTLE_TAIL_STEPS = 50
SETTLE_TOL_MM = 0.02

MOUNTS = {
    "urdf": (tuple(float(v) for v in URDF_OPTICAL_OFFSET_POS),
             tuple(float(v) for v in URDF_OPTICAL_OFFSET_QUAT)),
    "preflip": ((-0.079498, 0.005355, 0.061),
                (0.653282, -0.653282, 0.270597, -0.270597)),
}
OPTICAL_OFFSET_POS, OPTICAL_OFFSET_QUAT = MOUNTS[args_cli.mount]

# Sphere 0 is the RED target. Every other colour satisfies r <= max(g, b), so none can
# enter the permissive red mask (`r > max(g, b) + margin`).
DECOY_COLOURS = [
    ("green", (0.10, 0.85, 0.20)),
    ("blue", (0.15, 0.25, 0.95)),
    ("cyan", (0.10, 0.85, 0.90)),
    ("magenta", (0.85, 0.10, 0.85)),
]
N_SPHERES = max(1, min(args_cli.spheres, 1 + len(DECOY_COLOURS)))
SPHERES = [("S1", "red (target)", tuple(float(v) for v in TARGET_MARKER_COLOR))]
SPHERES += [(f"S{i + 2}", n, c) for i, (n, c) in enumerate(DECOY_COLOURS[:N_SPHERES - 1])]


@configclass
class LiveCentroidSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0),
    )
    robot = DUAL_PIPER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


scene_cfg = LiveCentroidSceneCfg(num_envs=1, env_spacing=4.0)

# Visual-only spheres: no collision_props at all, kinematic, gravity off. They cannot
# fall, be pushed, or perturb the arm. Spawned parked underground.
for key, _label, colour in SPHERES:
    setattr(scene_cfg, key, RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{key}",
        spawn=sim_utils.SphereCfg(
            radius=RADIUS,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=colour, metallic=0.0, roughness=0.9),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True, disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=1e-4),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -50.0)),
    ))


def hide_zed_housing(stage) -> None:
    """Make the ZED housing visual invisible at runtime. Collisions are never touched."""
    print("\n--- ZED housing visual ---")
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
        print("  --keep_housing: housing left VISIBLE. Expect it to fill most of the frame;")
        print("  the URDF puts the optical frame INSIDE the 0.03 x 0.163 x 0.037 box.")
    for path in hidden:
        print(f"  {'FOUND (visible)' if args_cli.keep_housing else 'HIDDEN'}  {path}")
    for path in collisions:
        print(f"  KEPT (collision, untouched)  {path}")
    if not hidden:
        print(f"  <no '/visuals' Xform under {HOUSING_LINK} -- nothing was hidden>")


def spawn_camera() -> Camera:
    """The P3.5 camera: 154x112, focal SOLVED from the half-FOV so fx follows the resolution."""
    q_ros = torch.tensor([OPTICAL_OFFSET_QUAT], dtype=torch.float64)
    q_gl = math_utils.convert_camera_frame_orientation_convention(
        q_ros, origin="ros", target="opengl")[0]
    spawn_cfg = sim_utils.PinholeCameraCfg(
        focal_length=FOCAL_LENGTH,
        horizontal_aperture=CAMERA_HORIZONTAL_APERTURE,
        vertical_aperture=CAMERA_HORIZONTAL_APERTURE * H / W,
        clipping_range=CLIP_RANGE,
    )
    spawn_cfg.func(CAM_PATH, spawn_cfg,
                   translation=OPTICAL_OFFSET_POS,
                   orientation=tuple(float(v) for v in q_gl))
    return Camera(cfg=CameraCfg(
        prim_path=CAM_PATH, update_period=0.0, width=W, height=H,
        data_types=["rgb", DEPTH_ANNOTATOR],
        update_latest_camera_pose=True, spawn=None,
        offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0),
                                   convention="ros"),
    ))


def spawn_zed_body_marker() -> None:
    """A ZED-shaped body on the wrist with the lens on the FRONT face, as real hardware sits.

    Drawn by this script; the robot asset on disk is unchanged. It exists because the URDF's
    own housing cannot be shown and looked through at the same time -- it puts the lens frame
    25 mm inside itself. This marker is what the URDF should compose to once that is fixed.
    """
    if args_cli.no_zed_body:
        print("\n--- ZED body marker ---\n  --no_zed_body: not drawn.")
        return
    R = math_utils.matrix_from_quat(
        torch.tensor([OPTICAL_OFFSET_QUAT], dtype=torch.float64))[0].numpy()
    centre_l6 = np.array(OPTICAL_OFFSET_POS) + R @ np.array([0.060, 0.016, -0.015])
    body_cfg = sim_utils.CuboidCfg(
        size=(0.163, 0.037, 0.030),
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.14, 0.14, 0.16), metallic=0.4, roughness=0.35),
    )
    body_cfg.func(ZED_BODY_PATH, body_cfg,
                  translation=tuple(float(v) for v in centre_l6),
                  orientation=OPTICAL_OFFSET_QUAT)
    print("\n--- ZED body marker ---")
    print(f"  drawn at {ZED_BODY_PATH}, visual only, lens on the FRONT face")


def open_wrist_viewport() -> bool:
    """Second Kit viewport bound to the camera prim, for scene context."""
    try:
        from omni.kit.viewport.utility import create_viewport_window
    except Exception as exc:
        print(f"  omni.kit.viewport.utility unavailable ({exc.__class__.__name__}: {exc})")
        return False
    try:
        window = create_viewport_window(
            name="Wrist Camera", width=args_cli.viewport_width,
            height=args_cli.viewport_height, position_x=64, position_y=64)
        if window is None:
            return False
        window.viewport_api.camera_path = CAM_PATH
        print(f"  viewport 'Wrist Camera' bound to {window.viewport_api.camera_path}")
        return True
    except Exception:
        traceback.print_exc()
        return False


def main() -> None:
    sim = SimulationContext(SimulationCfg(
        dt=1.0 / 60.0, device=args_cli.device,
        render=RenderCfg(antialiasing_mode="Off")))
    scene = InteractiveScene(scene_cfg)
    stage = sim.stage

    print("=" * 78)
    print("LIVE CENTROID VIEW -- GUI only, nothing written to disk")
    print("=" * 78, flush=True)

    # Both before sim.reset(): editing prims under the robot after the PhysX views exist
    # triggers a resync that nulls the articulation view.
    hide_zed_housing(stage)
    cam = spawn_camera()
    spawn_zed_body_marker()

    sim.reset()
    robot = scene["robot"]
    bid = robot.body_names.index("left_link6")
    dev = robot.data.body_pos_w.device
    off_p = torch.tensor([OPTICAL_OFFSET_POS], device=dev, dtype=torch.float32)
    off_q = torch.tensor([OPTICAL_OFFSET_QUAT], device=dev, dtype=torch.float32)

    def _frames_now():
        """(cam_pos, R_optical) composed from PhysX at the CURRENT state.

        Never `Camera.data.pos_w` and never the camera prim's USD transform: P3.5 measured
        both 422.7 mm off the composed pose, identically, even with
        `update_latest_camera_pose=True`. This is the P0.5 authority rule.
        """
        lp = robot.data.body_pos_w[:, bid, :]
        lq = robot.data.body_quat_w[:, bid, :]
        cp, cq = math_utils.combine_frame_transforms(lp, lq, off_p, off_q)
        return (cp[0].double().cpu().numpy(),
                math_utils.matrix_from_quat(cq)[0].double().cpu().numpy())

    def _T_now():
        p, R = _frames_now()
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, p
        return T

    def _phys_step(q_hold):
        robot.set_joint_position_target(q_hold)
        robot.write_data_to_sim()
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())

    def _place(asset, p_w):
        st = asset.data.default_root_state.clone()
        st[:, 0:3] = torch.tensor(np.asarray(p_w, dtype=np.float64),
                                  device=st.device, dtype=st.dtype)
        st[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=st.device, dtype=st.dtype)
        st[:, 7:] = 0.0
        asset.write_root_state_to_sim(st)

    def _grab(q_pin):
        """One physics step + settle renders, then read RGB, depth and the LIVE intrinsics.

        `q_pin` MUST be the SETTLED joint positions, never the commanded pose -- the arm
        rests at its PD equilibrium, which is not where it was commanded. Re-writing the
        command each frame teleports it back to the un-sagged pose and the camera jumps:
        41.289 mm against a 1.0 mm bound, measured 2026-08-30.
        """
        robot.write_joint_state_to_sim(q_pin, torch.zeros_like(q_pin))
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())
        for _ in range(3):
            sim.render()
            cam.update(sim.get_physics_dt(), force_recompute=True)
        sim.render()
        cam.update(sim.get_physics_dt(), force_recompute=True)
        rgb = cam.data.output["rgb"][0, ..., :3].detach().cpu().numpy().astype(np.uint8)
        depth = np.squeeze(
            cam.data.output[DEPTH_ANNOTATOR][0].detach().cpu().numpy()).astype(np.float32)
        K = cam.data.intrinsic_matrices[0].double().cpu().numpy()
        return rgb, depth, K

    # ---------------------------------------------------------------- settle, once
    q_home = robot.data.default_joint_pos.clone()
    robot.write_joint_state_to_sim(q_home, torch.zeros_like(q_home))
    for _ in range(12):
        _phys_step(q_home)
    p12 = _frames_now()[0]
    prev, step_mm = p12, []
    for _ in range(SETTLE_STEPS - 12):
        _phys_step(q_home)
        now = _frames_now()[0]
        step_mm.append(1000.0 * float(np.linalg.norm(now - prev)))
        prev = now
    tail = max(step_mm[-SETTLE_TAIL_STEPS:])
    print(f"\n  SETTLE  tail {tail:.5f} mm/step (tol {SETTLE_TOL_MM})   "
          f"step12->converged {1000.0 * float(np.linalg.norm(prev - p12)):.3f} mm")
    if tail > SETTLE_TOL_MM:
        print("  WARNING: still moving. Centroid comparisons will carry that motion.")

    Q_PIN = robot.data.joint_pos.clone()          # the SETTLED state, not q_home
    _, _, K_live = _grab(Q_PIN)
    K_expect = labels.default_intrinsics(W, H)
    dK = float(np.abs(K_live - K_expect).max())
    print(f"  LIVE INTRINSICS  fx {K_live[0, 0]:.4f} (expect {K_expect[0, 0]:.4f})   "
          f"cx,cy {K_live[0, 2]:.2f},{K_live[1, 2]:.2f}   max|dK| {dK:.5f}")
    if dK > 0.05:
        raise SystemExit(f"ABORT: live K disagrees with labels.default_intrinsics() by {dK:.4f}")
    K = K_live

    sim.set_camera_view(eye=(1.4, 1.2, 1.0), target=(0.0, 0.15, 0.45))
    print("\n--- viewport ---")
    open_wrist_viewport()

    objs = [scene[key] for key, _l, _c in SPHERES]
    rng = np.random.default_rng(args_cli.seed)

    def replace_spheres():
        """New placement for every sphere, drawn from the IMPORTED frustum sampler.

        Rejected: anything whose world position is below the floor. The wrist camera sits
        at world z ~ 0.19 m, so a downward-pointing ray puts a 0.3-0.75 m placement
        underground -- the same screen the P3.5 run needed.
        """
        T = _T_now()
        placed = []
        for obj in objs:
            for _ in range(30):
                p_cam = p3gen._p_cam_in_frustum(rng, K)
                p_w = geometry.transform_point(T, p_cam)
                if p_w[2] > RADIUS + 0.02:
                    break
            _place(obj, p_w)
            placed.append(p_w)
        return placed, T

    # ---------------------------------------------------------------- live window
    import matplotlib
    matplotlib.use("TkAgg", force=True)   # Kit sets MPLBACKEND in some configurations, and a
    import matplotlib.pyplot as plt       # non-interactive backend draws to nothing.

    plt.ion()
    fig, (ax_rgb, ax_d) = plt.subplots(1, 2, figsize=(12, 5.2))
    fig.canvas.manager.set_window_title(
        f"wrist camera {W}x{H} — centroid live  ({args_cli.mount} mount)")

    placed, T_render = replace_spheres()
    rgb, depth, _ = _grab(Q_PIN)
    im_rgb = ax_rgb.imshow(rgb, interpolation="nearest")
    cmap = matplotlib.colormaps["turbo"].copy()   # .copy(): mpl 3.9+ refuses in-place edits
    cmap.set_bad(color="black")
    finite = np.isfinite(depth) & (depth > 0)
    im_d = ax_d.imshow(np.where(finite, depth, np.nan), cmap=cmap,
                       interpolation="nearest", vmin=0.1, vmax=1.4)
    fig.colorbar(im_d, ax=ax_d, label="metres  (black = no return)")
    for ax in (ax_rgb, ax_d):
        ax.set_xticks([]); ax.set_yticks([])
    txt = fig.text(0.01, 0.015, "", family="monospace", fontsize=8, va="bottom")

    state = {"stop": False, "force": False}
    fig.canvas.mpl_connect(
        "key_press_event",
        lambda e: state.update(stop=True) if e.key in ("q", "escape")
        else (state.update(force=True) if e.key == " " else None))
    fig.canvas.mpl_connect("close_event", lambda _e: state.update(stop=True))

    print("\n" + "=" * 78)
    print("RUNNING — SPACE re-places now, q/ESC quits, or close either window.")
    print("=" * 78, flush=True)

    n, t_last = 0, 0.0
    artists: list = []
    try:
        while simulation_app.is_running() and not state["stop"]:
            now = time.perf_counter()
            if state["force"] or (now - t_last) >= args_cli.period:
                placed, _ = replace_spheres()
                state["force"] = False
                t_last = now
                n += 1

            rgb, depth, _ = _grab(Q_PIN)
            # THE AUTHORITY RULE: recompose AFTER the step that produced this frame.
            T_render = _T_now()
            T_inv = geometry.invert_transform(T_render)

            for a in artists:
                a.remove()
            artists = []

            lines = []
            for (key, name, _c), p_w in zip(SPHERES, placed):
                p_cam = geometry.transform_point(T_inv, p_w)
                if p_cam[2] <= 0:
                    lines.append(f"{key} {name:<13s} BEHIND the lens")
                    continue
                u, v = geometry.project(p_cam, K)
                artists.append(ax_rgb.plot(u, v, marker="+", ms=13, mew=1.8,
                                           color="white", ls="none")[0])
                artists.append(ax_rgb.annotate(
                    key, (u, v), textcoords="offset points", xytext=(6, 4),
                    fontsize=7, color="white"))
                lines.append(f"{key} {name:<13s} truth uv ({u:6.2f},{v:6.2f})  "
                             f"range {np.linalg.norm(p_cam):.3f} m")

            det = baseline_estimate.detect_red_blob(rgb, depth, strict=False)
            est = baseline_estimate.recover_point_cam(rgb, depth, K, RADIUS)
            p_cam_true = geometry.transform_point(T_inv, placed[0])
            n_analytic = synthetic._footprint_px(
                synthetic.Sphere(p_cam_true, RADIUS), K, H, W, 512) if p_cam_true[2] > 0 else 0

            if det is not None:
                artists.append(ax_rgb.plot(det.uv[0], det.uv[1], marker="x", ms=11, mew=2.0,
                                           color="black", ls="none")[0])
            if (est is not None and det is not None
                    and est.point_cam[2] > 0 and p_cam_true[2] > 0):
                ue, ve = geometry.project(est.point_cam, K)
                artists.append(ax_rgb.plot(ue, ve, marker="o", ms=13, mfc="none", mew=1.8,
                                           color="yellow", ls="none")[0])
                uv_true = geometry.project(p_cam_true, K)
                err_mm = 1000.0 * float(np.linalg.norm(est.point_cam - p_cam_true))
                cosang = float(np.dot(est.point_cam, p_cam_true) / max(
                    np.linalg.norm(est.point_cam) * np.linalg.norm(p_cam_true), 1e-12))
                bearing = math.degrees(math.acos(float(np.clip(cosang, -1.0, 1.0))))
                lines.append(
                    f"MEASURED  centroid ({det.uv[0]:6.2f},{det.uv[1]:6.2f})  "
                    f"du,dv ({det.uv[0] - uv_true[0]:+.2f},{det.uv[1] - uv_true[1]:+.2f}) px   "
                    f"3-D err {err_mm:6.2f} mm   recover-bearing {bearing:.3f} deg   "
                    f"core {est.n_core_px} px (r={est.core_radius_px:.2f})")
                lines.append(
                    f"          detected {det.area_px} px vs analytic footprint "
                    f"{n_analytic} px"
                    + ("   <-- LEAK? detected exceeds 2x analytic"
                       if n_analytic and det.area_px > 2 * n_analytic else ""))
            else:
                why = ("target behind the lens" if p_cam_true[2] <= 0
                       else "no red pixels with valid depth" if det is None
                       else "depth reduction failed")
                lines.append(f"MEASURED  NOT DETECTED ({why}) — analytic footprint "
                             f"{n_analytic} px. This is the HIDDEN/edge regime.")

            im_rgb.set_data(rgb)
            finite = np.isfinite(depth) & (depth > 0)
            im_d.set_data(np.where(finite, depth, np.nan))
            ax_rgb.set_title("RGB — white + truth, black x centroid, yellow o recovered",
                             fontsize=9)
            ax_d.set_title(f"depth — placement {n}, {100 * finite.mean():.1f}% with a return",
                           fontsize=9)
            txt.set_text("\n".join(lines))
            fig.subplots_adjust(bottom=0.10 + 0.028 * len(lines))
            fig.canvas.draw_idle()
            fig.canvas.flush_events()
            plt.pause(0.03)
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        plt.close(fig)


try:
    main()
except Exception:
    traceback.print_exc()
finally:
    # simulation_app.close() routinely hangs for minutes holding GPU memory (measured
    # 2026-08-30: 13 s of work, 20 min of shutdown). Nothing is buffered by this point.
    sys.stdout.flush()
    os._exit(0)
