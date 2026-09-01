"""Diagnostic: is the target sphere actually rendering, in colour, unoccluded?

Answers three questions the pass/fail verifier cannot separate:

  1. Does the sphere appear in the RGB image AT ALL, and is it the configured
     saturated red? (Every frame captured so far was effectively greyscale:
     max per-pixel saturation 13/255.)
  2. When check 7's depth probe disagrees with the true target Z, is that
     because the sphere is missing or because the arm's own geometry occludes
     it? (One frame measured 0.0229 m against a true 0.331 m.)
  3. Is the USD material prim actually created and bound to the sphere mesh?

    .venv/bin/python -u scripts/vision/diag_marker_render.py
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Diagnose target-sphere rendering.")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=60)
parser.add_argument(
    "--checkpoint",
    type=str,
    default="logs/rsl_rl/dual_piper_reach_est_v3/2026-07-03_12-42-50/model_1499.pt",
)
parser.add_argument("--out_dir", type=str, default="outputs/vision_marker_diag")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import os

import gymnasium as gym
import numpy as np
import torch
from PIL import Image
from pxr import UsdShade

import isaac_so_arm101.tasks  # noqa: F401
import isaac_so_arm101.training.mdp as teacher_mdp
import isaaclab.utils.math as math_utils
import isaaclab_tasks  # noqa: F401
from isaac_so_arm101.training.dual_piper_teacher_env_cfg import (
    ZED_OPTICAL_OFFSET_POS,
    ZED_OPTICAL_OFFSET_QUAT,
)
from isaaclab_tasks.utils import load_cfg_from_registry
from torch import nn

TASK = "Isaac-Dual-Piper-Reach-Vision-v0"
out_dir = os.path.abspath(args_cli.out_dir)
os.makedirs(out_dir, exist_ok=True)

cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
cfg.scene.num_envs = args_cli.num_envs
env = gym.make(TASK, cfg=cfg)
u = env.unwrapped
cam = u.scene["wrist_cam"]
device = u.device

# ---------------------------------------------------------------------------
# Q3: material prim + binding, straight off the stage.
# ---------------------------------------------------------------------------
print("\n" + "=" * 72 + "\nMATERIAL BINDING\n" + "=" * 72, flush=True)
stage = u.sim.stage
for p in stage.Traverse():
    path = str(p.GetPath())
    if path.startswith("/World/envs/env_0/TargetMarker"):
        print(f"  {path}  <{p.GetTypeName()}>")
        if p.GetTypeName() == "Shader":
            for attr in p.GetAttributes():
                n = attr.GetName()
                if "diffuse" in n or "info:id" in n or "metallic" in n or "roughness" in n:
                    print(f"      {n} = {attr.Get()}")
        b = UsdShade.MaterialBindingAPI(p)
        if p.HasAPI(UsdShade.MaterialBindingAPI):
            rel = b.GetDirectBindingRel().GetTargets()
            if rel:
                print(f"      -> bound material: {rel}")

# ---------------------------------------------------------------------------
# Frozen v3 actor.
# ---------------------------------------------------------------------------
ck = torch.load(os.path.abspath(args_cli.checkpoint), map_location=device, weights_only=False)
sd = {k[len("actor.") :]: v for k, v in ck["model_state_dict"].items() if k.startswith("actor.")}
actor = nn.Sequential(
    nn.Linear(sd["0.weight"].shape[1], sd["0.weight"].shape[0]), nn.ELU(),
    nn.Linear(sd["2.weight"].shape[1], sd["2.weight"].shape[0]), nn.ELU(),
    nn.Linear(sd["4.weight"].shape[1], sd["4.weight"].shape[0]),
)
actor.load_state_dict(sd)
actor.to(device).eval()

obs, _ = env.reset()
K = cam.data.intrinsic_matrices[0].cpu().numpy()
W, H = cfg.scene.wrist_cam.width, cfg.scene.wrist_cam.height
R_MARK = 0.025

print("\n" + "=" * 72)
print("PER-FRAME PROBE — project the sphere centre, read that pixel")
print("=" * 72)
print(" step env    u     v   inFOV | trueZ  depth@px  d-err | RGB@px      maxSat "
      "| redPx  near5cm", flush=True)

saved = 0
for step in range(args_cli.steps):
    with torch.inference_mode():
        act = actor(obs["policy"])
    obs, _, _, _, _ = env.step(act)

    # Label the frame with the pose the sphere HAD when it was rendered.
    tgt_w = u.target_marker_pose_w[:, :3]
    opt_pos, opt_quat = teacher_mdp.dual_piper_teacher_obs._optical_frame_world_pose(
        u, "left_link6", ZED_OPTICAL_OFFSET_POS, ZED_OPTICAL_OFFSET_QUAT
    )
    rgb = cam.data.output["rgb"]
    depth = cam.data.output["distance_to_image_plane"]

    for e in range(u.num_envs):
        Rm = math_utils.matrix_from_quat(opt_quat[e].unsqueeze(0))[0]
        p_opt = Rm.T @ (tgt_w[e] - opt_pos[e])
        x, y, z = (float(v) for v in p_opt)
        if z <= 0:
            continue
        uu = K[0, 0] * x / z + K[0, 2]
        vv = K[1, 1] * y / z + K[1, 2]
        ui, vi = int(round(uu)), int(round(vv))
        if not (0 <= ui < W and 0 <= vi < H):
            continue

        im = rgb[e].cpu().numpy()[..., :3].astype(int)
        d = depth[e, ..., 0].cpu().numpy()
        px = im[vi, ui]
        sat = int((im.max(2) - im.min(2)).max())
        redness = im[:, :, 0] - (im[:, :, 1] + im[:, :, 2]) / 2.0
        near5 = float((np.isfinite(d) & (d > 0) & (d < 0.05)).mean())
        dv = float(d[vi, ui])
        print(f" {step:4d} {e:3d} {uu:6.1f}{vv:6.1f}   yes  | {z:5.3f}  {dv:7.4f} "
              f"{dv - z:+6.3f} | {str(px):12s} {sat:4d}  | {redness.max():5.1f}  {near5:5.1%}",
              flush=True)

        # Save the first few probed frames, upscaled, with a crosshair.
        if saved < 4:
            big = Image.fromarray(im.astype(np.uint8)).resize((W * 6, H * 6), Image.NEAREST)
            a = np.asarray(big).copy()
            cy, cx = vi * 6 + 3, ui * 6 + 3
            a[max(0, cy - 8):cy + 8, max(0, cx - 1):cx + 1] = [0, 255, 0]
            a[max(0, cy - 1):cy + 1, max(0, cx - 8):cx + 8] = [0, 255, 0]
            f = os.path.join(out_dir, f"probe_s{step:03d}_e{e}_rgb.png")
            Image.fromarray(a).save(f)
            print(f"       saved {f}")
            saved += 1

env.close()
print("\ndone", flush=True)
simulation_app.close()
