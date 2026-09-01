"""Diagnostic: name the geometry that fills the near half of the wrist camera.

`diag_marker_render.py` established that ~48% of every wrist-camera frame sits
at a fixed ~0.0285 m from the lens — fixed across steps and envs, so it is
rigidly attached to the camera's own link. This script names the prim by adding
instance-id segmentation to the same camera and histogramming the prim paths of
the pixels closer than 5 cm.

Knowing which link it is decides the fix: a camera that is merely mounted a few
cm too far into the wrist is repositionable, whereas the arm's forearm crossing
the lower field is a mount-geometry problem.

    .venv/bin/python -u scripts/vision/diag_occluder.py
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Identify the wrist-camera occluder.")
parser.add_argument("--num_envs", type=int, default=2)
parser.add_argument("--steps", type=int, default=12)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from collections import Counter

import gymnasium as gym
import numpy as np
import torch

import isaac_so_arm101.tasks  # noqa: F401
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import load_cfg_from_registry

TASK = "Isaac-Dual-Piper-Reach-Vision-v0"


def find_id_to_labels(obj, depth_left=4):
    """cam.data.info nests differently across IsaacLab versions; just search it."""
    if depth_left < 0:
        return {}
    if isinstance(obj, dict):
        if "idToLabels" in obj:
            return obj["idToLabels"]
        for v in obj.values():
            got = find_id_to_labels(v, depth_left - 1)
            if got:
                return got
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            got = find_id_to_labels(v, depth_left - 1)
            if got:
                return got
    return {}


def main():
    cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    cfg.scene.num_envs = args_cli.num_envs
    cfg.scene.wrist_cam.data_types = [
        "rgb",
        "distance_to_image_plane",
        "instance_id_segmentation_fast",
    ]
    cfg.scene.wrist_cam.colorize_instance_id_segmentation = False

    env = gym.make(TASK, cfg=cfg)
    u = env.unwrapped
    cam = u.scene["wrist_cam"]
    env.reset()

    zero = torch.zeros(u.num_envs, 12, device=u.device)
    for _ in range(args_cli.steps):
        env.step(zero)

    depth = cam.data.output["distance_to_image_plane"]
    seg = cam.data.output["instance_id_segmentation_fast"]
    id_to_labels = find_id_to_labels(cam.data.info)

    print("\n" + "=" * 72)
    print("WHAT IS IN FRONT OF THE WRIST CAMERA")
    print("=" * 72, flush=True)
    H, W = depth.shape[1], depth.shape[2]
    print(f"  image {W}x{H}, {u.num_envs} envs, idToLabels entries: {len(id_to_labels)}\n")

    for e in range(u.num_envs):
        d = depth[e, ..., 0].cpu().numpy()
        s = seg[e, ..., 0].cpu().numpy() if seg.ndim == 4 else seg[e].cpu().numpy()
        finite = np.isfinite(d) & (d > 0)
        near = finite & (d < 0.05)
        print(f"  --- env {e} ---")
        print(f"  pixels closer than 5 cm : {near.mean():.1%}")
        if near.any():
            print(f"  their depth: min {d[near].min():.4f}  max {d[near].max():.4f}  "
                  f"median {np.median(d[near]):.4f} m")
            counts = Counter(s[near].ravel().tolist())
            for sid, n in counts.most_common(6):
                label = id_to_labels.get(str(sid), id_to_labels.get(sid, "<unknown>"))
                print(f"    {n:6d} px ({n / near.sum():6.1%})  id={sid}  {label}")
        rows = near.mean(axis=1)
        first = int(np.argmax(rows > 0.5)) if (rows > 0.5).any() else -1
        print(f"  first image row that is >50% near-geometry: {first} of {H}")
        # Whole-image label histogram, for context on what else is in view.
        allc = Counter(s.ravel().tolist())
        print("  whole-image labels:")
        for sid, n in allc.most_common(6):
            label = id_to_labels.get(str(sid), id_to_labels.get(sid, "<unknown>"))
            print(f"    {n:6d} px ({n / s.size:6.1%})  id={sid}  {label}")
        print(flush=True)

    print("  idToLabels table:")
    for k, v in list(id_to_labels.items())[:40]:
        print(f"    {k}: {v}")

    env.close()


try:
    main()
except Exception:
    import traceback

    traceback.print_exc()
finally:
    simulation_app.close()
