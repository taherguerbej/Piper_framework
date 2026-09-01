"""Test whether the wrist camera's near-field occluder is the ZED housing mesh.

The analytic ZED_OPTICAL_OFFSET puts the rendered camera 2.6 cm BEHIND the
URDF's own `left_zed_left_camera_frame_optical`, i.e. inside/behind the ZED
body the camera is supposed to BE. That would explain a fixed ~0.0285 m surface
filling the lower ~48% of every frame.

This measures the near-field fraction before and after making the ZED link
prims invisible. A real camera never sees its own housing, so hiding it is a
legitimate fix IF that is what the occluder actually is — this script decides
whether it is.

    .venv/bin/python -u scripts/vision/diag_hide_zed_body.py
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Hide the ZED body and re-measure occlusion.")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=12)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch
from PIL import Image
from pxr import UsdGeom

import isaac_so_arm101.tasks  # noqa: F401
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import load_cfg_from_registry

TASK = "Isaac-Dual-Piper-Reach-Vision-v0"
OUT = "/tmp/claude-1000/-mnt-data-oscbf-piper-fork/04692ce9-e2d7-409d-9dbb-bcfbd62f69a1/scratchpad"


def near_stats(cam, n_envs):
    d = cam.data.output["distance_to_image_plane"]
    fracs, meds = [], []
    for e in range(n_envs):
        de = d[e, ..., 0].cpu().numpy()
        fin = np.isfinite(de) & (de > 0)
        near = fin & (de < 0.05)
        fracs.append(near.mean())
        meds.append(float(np.median(de[near])) if near.any() else float("nan"))
    return float(np.mean(fracs)), float(np.nanmean(meds))


def save(cam, tag):
    im = cam.data.output["rgb"][0].cpu().numpy()[..., :3].astype(np.uint8)
    big = Image.fromarray(im).resize((im.shape[1] * 5, im.shape[0] * 5), Image.NEAREST)
    p = f"{OUT}/zedhide_{tag}.png"
    big.save(p)
    print(f"    saved {p}")


def main():
    cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
    cfg.scene.num_envs = args_cli.num_envs
    env = gym.make(TASK, cfg=cfg)
    u = env.unwrapped
    cam = u.scene["wrist_cam"]
    env.reset()
    zero = torch.zeros(u.num_envs, 12, device=u.device)
    for _ in range(args_cli.steps):
        env.step(zero)

    f0, m0 = near_stats(cam, u.num_envs)
    print("\n" + "=" * 72)
    print("BEFORE hiding the ZED body")
    print("=" * 72)
    print(f"  mean fraction of image closer than 5 cm : {f0:.1%}")
    print(f"  median depth of those pixels            : {m0:.4f} m")
    save(cam, "before")

    # Hide every ZED-mount prim on the LEFT arm, in every env.
    stage = u.sim.stage
    hidden = []
    for prim in stage.Traverse():
        p = str(prim.GetPath())
        if "/Robot/left_zed" in p and prim.IsA(UsdGeom.Imageable):
            UsdGeom.Imageable(prim).MakeInvisible()
            hidden.append(p)
    print(f"\n  made {len(hidden)} ZED prims invisible, e.g.:")
    for p in hidden[:6]:
        print(f"    {p}")

    for _ in range(args_cli.steps):
        env.step(zero)

    f1, m1 = near_stats(cam, u.num_envs)
    print("\n" + "=" * 72)
    print("AFTER hiding the ZED body")
    print("=" * 72)
    print(f"  mean fraction of image closer than 5 cm : {f1:.1%}")
    print(f"  median depth of those pixels            : {m1:.4f} m")
    save(cam, "after")

    print("\n  VERDICT: ", end="")
    if f0 > 0.2 and f1 < 0.05:
        print("the near-field occluder IS the ZED housing mesh — hiding it clears the view.")
    elif f1 < f0 * 0.5:
        print(f"the ZED housing is most of it ({f0:.1%} -> {f1:.1%}), but something else remains.")
    else:
        print(f"NOT (mainly) the ZED housing — {f0:.1%} -> {f1:.1%}. Look elsewhere.")

    env.close()


try:
    main()
except Exception:
    import traceback

    traceback.print_exc()
finally:
    simulation_app.close()
