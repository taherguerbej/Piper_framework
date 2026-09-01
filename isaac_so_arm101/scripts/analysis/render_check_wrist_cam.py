"""Render check for the wrist TiledCamera. Rendering only — no policy work, no training.

Runs the vision env with the camera mounted at either offset and reports what the
sensor actually returns, so the before/after of the optical-frame fix is measured
rather than argued:

SUPERSEDED 2026-08-14 — the before/after this script was built to measure no longer
exists, and its description of it was backwards. Read this before running it.

    --mount analytic   ZED_OPTICAL_OFFSET_* — a pure Rz(-45 deg), so its +Z IS
                       link6's +Z, the gripper approach axis. This was described
                       here as the "before" / the broken one. It was neither: it
                       was correct all along.
    --mount urdf       URDF_OPTICAL_OFFSET_*, the composed dual_piper.urdf chain.

The real bug was a missing `-1.5708` pitch on `left_zed_mount_joint`, which aimed the
chain 90.0000 deg off link6 +Z. Fixing the URDF made the chain reproduce the constant
to 0.0026 mm / 0.00035 deg — so **both presets above now resolve to the same frame**
and this script can no longer render a "before" at all. Use
`scripts/analysis/static_depth_test.py --mount preflip` or
`scripts/analysis/live_camera_view.py --mount preflip`, which carry the pre-fix
transform as a literal, and prefer `static_depth_test.py` generally: it has gates,
depth, and a real negative control (`--place-mount`).

The mount is overridden on a locally loaded cfg; nothing persistent changes. The
render resolution is bumped to 320x240 for this diagnostic ONLY — 98x70 is too
small to eyeball. Note that changes the aspect ratio (4:3 vs 1.4:1), so the
VERTICAL fov differs from the training cfg; horizontal aperture and focal length
are untouched, so the horizontal fov is the same.

    .venv/bin/python -u scripts/analysis/render_check_wrist_cam.py --mount analytic
    .venv/bin/python -u scripts/analysis/render_check_wrist_cam.py --mount urdf
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Wrist-camera render check.")
parser.add_argument("--mount", choices=["analytic", "urdf"], default="urdf")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=20)
parser.add_argument("--width", type=int, default=320)
parser.add_argument("--height", type=int, default=240)
parser.add_argument(
    "--checkpoint",
    type=str,
    default="logs/rsl_rl/dual_piper_reach_est_v3/2026-07-03_12-42-50/model_1499.pt",
)
parser.add_argument("--out_dir", type=str, default="outputs/wrist_cam_render_check")
parser.add_argument(
    "--hide_zed_housing",
    action="store_true",
    help=(
        "Diagnostic-only USD override: hide just the left_zed_camera_center "
        "visuals Xform. Collision prims and the source URDF are untouched."
    ),
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True  # RTX sensors only render with cameras enabled

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import math
import os

import gymnasium as gym
import matplotlib
import numpy as np
import torch
from PIL import Image
from pxr import UsdGeom

matplotlib.use("Agg")
import matplotlib.cm as cm

import isaac_so_arm101.tasks  # noqa: F401  (registers the gym ids)
import isaaclab.utils.math as math_utils
import isaaclab_tasks  # noqa: F401
from isaac_so_arm101.training.dual_piper_teacher_env_cfg import (
    ZED_OPTICAL_OFFSET_POS,
    ZED_OPTICAL_OFFSET_QUAT,
)
from isaac_so_arm101.training.dual_piper_vision_env_cfg import (
    URDF_OPTICAL_OFFSET_POS,
    URDF_OPTICAL_OFFSET_QUAT,
)
from isaaclab.sensors import TiledCameraCfg
from isaaclab_tasks.utils import load_cfg_from_registry
from torch import nn

TASK = "Isaac-Dual-Piper-Reach-Vision-v0"
NEAR_LO, NEAR_HI = 0.028, 0.030  # the plane observed with the ANALYTIC mount
# Log-ish bins spanning near field to background, for the reported histogram.
DEPTH_BINS = np.array([0.0, 0.015, 0.020, 0.025, 0.030, 0.040, 0.060, 0.10,
                       0.20, 0.35, 0.50, 1.0, 2.0, 5.0, 1e9])
MOUNTS = {
    "analytic": (ZED_OPTICAL_OFFSET_POS, ZED_OPTICAL_OFFSET_QUAT),
    "urdf": (URDF_OPTICAL_OFFSET_POS, URDF_OPTICAL_OFFSET_QUAT),
}

out_name = f"{args_cli.mount}_no_housing" if args_cli.hide_zed_housing else args_cli.mount
out_dir = os.path.join(os.path.abspath(args_cli.out_dir), out_name)
os.makedirs(out_dir, exist_ok=True)


def depth_colormap_png(path: str, depth: np.ndarray) -> None:
    """Depth -> turbo colormap PNG. Non-finite / non-positive pixels are black."""
    finite = np.isfinite(depth) & (depth > 0)
    img = np.zeros((*depth.shape, 3), dtype=np.uint8)
    if finite.any():
        lo, hi = float(depth[finite].min()), float(depth[finite].max())
        norm = np.clip((depth - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        rgb = (cm.turbo(norm)[..., :3] * 255).astype(np.uint8)
        img[finite] = rgb[finite]
    Image.fromarray(img).save(path)


def saturation(rgb: np.ndarray) -> np.ndarray:
    """Per-pixel HSV saturation on the 0-255 scale: (max-min) over channels."""
    c = rgb[..., :3].astype(np.int16)
    return c.max(axis=-1) - c.min(axis=-1)


# ---------------------------------------------------------------------------
# Scene.
# ---------------------------------------------------------------------------

cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
cfg.scene.num_envs = args_cli.num_envs
cfg.scene.wrist_cam.width = args_cli.width
cfg.scene.wrist_cam.height = args_cli.height
pos, quat = MOUNTS[args_cli.mount]
cfg.scene.wrist_cam.offset = TiledCameraCfg.OffsetCfg(pos=pos, rot=quat, convention="ros")

print("=" * 78)
print(f"WRIST-CAMERA RENDER CHECK  —  mount = {args_cli.mount}")
print("=" * 78)
print(f"  offset pos  = {np.round(pos, 6)}")
print(f"  offset quat = {np.round(quat, 6)}  (wxyz, convention=ros)")
R_off = math_utils.matrix_from_quat(torch.tensor([quat], dtype=torch.float64))[0].numpy()
print(f"  optical +Z in link6 = {np.round(R_off[:, 2], 4)}")
print(f"  resolution  = {args_cli.width}x{args_cli.height} (diagnostic override)", flush=True)

env = gym.make(TASK, cfg=cfg)
u = env.unwrapped
cam = u.scene["wrist_cam"]
device = u.device

# Diagnostic render-only override, deliberately applied before reset/PhysX view
# creation. The URDF importer creates separate ``visuals`` and ``collisions``
# Xforms; only the visual child of the *housing* link is hidden. In particular,
# do not hide the other ZED links and do not alter any collision/physics prim.
if args_cli.hide_zed_housing:
    housing_visuals, housing_collisions = [], []
    for prim in u.sim.stage.Traverse():
        path = str(prim.GetPath())
        if "/left_zed_camera_center/" not in path:
            continue
        if path.endswith("/visuals") and prim.IsA(UsdGeom.Imageable):
            UsdGeom.Imageable(prim).MakeInvisible()
            housing_visuals.append(path)
        elif path.endswith("/collisions"):
            housing_collisions.append(path)
    if not housing_visuals:
        raise RuntimeError(
            "Could not find any left_zed_camera_center visual prims to hide; "
            "refusing to run a misleading no-housing diagnostic."
        )
    print("  diagnostic USD override: hidden housing visuals only:")
    for path in housing_visuals:
        print(f"    HIDDEN {path}")
    for path in housing_collisions:
        print(f"    KEPT   {path} (collision/physics untouched)")

ckpt = torch.load(os.path.abspath(args_cli.checkpoint), map_location=device, weights_only=False)
sd = {k[len("actor.") :]: v for k, v in ckpt["model_state_dict"].items() if k.startswith("actor.")}
actor = nn.Sequential(
    nn.Linear(sd["0.weight"].shape[1], sd["0.weight"].shape[0]), nn.ELU(),
    nn.Linear(sd["2.weight"].shape[1], sd["2.weight"].shape[0]), nn.ELU(),
    nn.Linear(sd["4.weight"].shape[1], sd["4.weight"].shape[0]),
)
actor.load_state_dict(sd)
actor.to(device).eval()

obs, _ = env.reset()
W, H = args_cli.width, args_cli.height

# ---------------------------------------------------------------------------
# Roll out and measure.
# ---------------------------------------------------------------------------

print("\n" + "-" * 78)
print("step env |    u    v  inFrame |  trueZ  depth@px    err | maxSat  nearPlane%")
print("-" * 78, flush=True)

agg = {
    "sat": [], "near": [], "err": [], "inframe": 0, "n": 0,
    "dmin": [], "d05": [], "dmed": [], "dmax": [],
    "plane_at": [], "plane_frac": [], "under10": [], "hist": None,
}
saved = 0
for step in range(args_cli.steps):
    with torch.inference_mode():
        act = actor(obs["policy"])
    obs, _, _, _, _ = env.step(act)

    # Pose the sphere HAD when this frame was rendered (not a fresh command read).
    target_w = u.target_marker_pose_w[:, :3]
    # Sensor's own reported pose in the ROS optical convention — correct for
    # whichever mount is active, so the projection can never silently use the
    # frame we are testing AGAINST.
    cam_pos_w = cam.data.pos_w
    cam_quat_w = getattr(cam.data, "quat_w_ros", cam.data.quat_w_world)

    rgb_all = cam.data.output["rgb"]
    depth_all = cam.data.output["distance_to_image_plane"]

    for e in range(u.num_envs):
        rgb = rgb_all[e].cpu().numpy()[..., :3]
        depth = depth_all[e, ..., 0].cpu().numpy()
        K = cam.data.intrinsic_matrices[e].cpu().numpy()

        finite = np.isfinite(depth) & (depth > 0)
        near_frac = float(((depth >= NEAR_LO) & (depth <= NEAR_HI) & finite).mean())
        # Don't assume the constant plane sits in NEAR_LO..NEAR_HI — the plane
        # moves when the mount moves. Find the modal 2 mm bin under 10 cm and
        # report where it actually is and how much of the frame it owns.
        close = depth[finite & (depth < 0.10)]
        if close.size:
            hist, edges = np.histogram(close, bins=np.arange(0.0, 0.102, 0.002))
            k = int(hist.argmax())
            agg["plane_at"].append(float((edges[k] + edges[k + 1]) / 2))
            agg["plane_frac"].append(float(hist[k] / depth.size))
            agg["under10"].append(float(close.size / depth.size))
        else:
            agg["plane_at"].append(float("nan"))
            agg["plane_frac"].append(0.0)
            agg["under10"].append(0.0)
        sat_max = int(saturation(rgb).max())
        agg["sat"].append(sat_max)
        agg["near"].append(near_frac)
        agg["n"] += 1
        if finite.any():
            d = depth[finite]
            h, _ = np.histogram(d, bins=DEPTH_BINS)
            agg["hist"] = h if agg["hist"] is None else agg["hist"] + h
            agg["dmin"].append(float(d.min()))
            agg["d05"].append(float(np.percentile(d, 5)))
            agg["dmed"].append(float(np.median(d)))
            agg["dmax"].append(float(d.max()))

        # Project the sphere centre through the active camera frame.
        R = math_utils.matrix_from_quat(cam_quat_w[e].unsqueeze(0))[0]
        p_opt = R.T @ (target_w[e] - cam_pos_w[e])
        x, y, z = (float(v) for v in p_opt)
        uu = vv = float("nan")
        in_frame = False
        d_px = err = float("nan")
        if z > 0:
            uu = K[0, 0] * x / z + K[0, 2]
            vv = K[1, 1] * y / z + K[1, 2]
            ui, vi = int(round(uu)), int(round(vv))
            if 0 <= ui < W and 0 <= vi < H:
                in_frame = True
                agg["inframe"] += 1
                d_px = float(depth[vi, ui])
                err = d_px - z
                agg["err"].append(abs(err))

        if e == 0 and step % 4 == 0:
            print(
                f"{step:4d} {e:3d} | {uu:6.1f} {vv:5.1f}  {str(in_frame):7s} | "
                f"{z:6.3f} {d_px:8.4f} {err:6.3f} | {sat_max:6d}  {near_frac:8.1%}",
                flush=True,
            )

        # Save frames for env 0 where the sphere is actually in frame.
        if e == 0 and in_frame and saved < 4 and step >= 2:
            tag = f"s{step:03d}_env0"
            Image.fromarray(rgb.astype(np.uint8)).save(os.path.join(out_dir, f"{tag}_rgb.png"))
            depth_colormap_png(os.path.join(out_dir, f"{tag}_depth.png"), depth)
            saved += 1

# Fallback: if the sphere was never in frame, still save something to look at.
if saved == 0:
    rgb = cam.data.output["rgb"][0].cpu().numpy()[..., :3]
    depth = cam.data.output["distance_to_image_plane"][0, ..., 0].cpu().numpy()
    Image.fromarray(rgb.astype(np.uint8)).save(os.path.join(out_dir, "last_env0_rgb.png"))
    depth_colormap_png(os.path.join(out_dir, "last_env0_depth.png"), depth)

print("\n" + "=" * 78)
print(f"SUMMARY — mount={args_cli.mount}, {args_cli.steps} steps x {u.num_envs} envs")
print("=" * 78)
print(f"  max per-pixel saturation      : {max(agg['sat'])} / 255   (mean over frames {np.mean(agg['sat']):.1f})")
print(f"  depth min                     : {np.mean(agg['dmin']):.4f} m  (mean over frames)")
print(f"  depth 5th pct                 : {np.mean(agg['d05']):.4f} m")
print(f"  depth median                  : {np.mean(agg['dmed']):.4f} m")
print(f"  depth max                     : {np.mean(agg['dmax']):.4f} m")
print(f"  pixels in [{NEAR_LO}, {NEAR_HI}] m  : {np.mean(agg['near']):.1%}  <- band of the ANALYTIC-mount plane")
print(f"  modal near plane sits at      : {np.nanmean(agg['plane_at']):.4f} m")
print(f"    that 2 mm bin owns          : {np.mean(agg['plane_frac']):.1%} of the frame")
print(f"    all pixels closer than 10 cm: {np.mean(agg['under10']):.1%} of the frame")
print("\n  depth histogram (fraction of finite pixels):")
tot = agg["hist"].sum() if agg["hist"] is not None else 0
if tot:
    for i in range(len(DEPTH_BINS) - 1):
        lo, hi = DEPTH_BINS[i], DEPTH_BINS[i + 1]
        f = agg["hist"][i] / tot
        hi_s = "inf" if hi > 1e8 else f"{hi:.3f}"
        print(f"    [{lo:6.3f}, {hi_s:>6s}) m  {f:6.1%}  {'#' * int(round(f * 50))}")
print(f"  target in frame               : {agg['inframe']}/{agg['n']} frames")
if agg["err"]:
    print(f"  |depth@px - trueZ| mean       : {np.mean(agg['err']):.4f} m   min {np.min(agg['err']):.4f} m")
else:
    print("  |depth@px - trueZ|            : n/a (target never projected into frame)")
print(f"\n  images: {out_dir}", flush=True)

env.close()
simulation_app.close()
