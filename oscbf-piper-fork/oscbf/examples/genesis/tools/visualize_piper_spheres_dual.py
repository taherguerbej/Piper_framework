"""Visualize Piper's TWO sphere collision models simultaneously in Genesis.

Adapted from visualize_piper_spheres.py to overlay:
  - Dense external-collision model (12 spheres) in GREEN, via link_collision_data
  - Reduced self-collision model (5 spheres) in RED, via link_self_collision_data
  - Base self-collision sphere (1 sphere) in BLUE

The dense model is used for arm-vs-obstacle CBFs. The reduced model + base
sphere are used for self-collision and arm-vs-base CBFs. Seeing them
side-by-side lets you tune the reduced-model radii and the base sphere
without breaking the dense-model coverage.

Run:
    conda activate oscbf
    python -m oscbf.examples.genesis.tools.visualize_piper_spheres_dual
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import jax.numpy as jnp
import imageio.v3 as iio

import genesis as gs

from oscbf.core.manipulator import load_piper
from oscbf.assets import ASSETS_DIR
PIPER_URDF = ASSETS_DIR / "piper" / "piper.urdf"


def _grab(cam):
    rgb = cam.render()[0]
    if isinstance(rgb, torch.Tensor):
        rgb = rgb.cpu().numpy()
    if rgb.ndim == 4:
        rgb = rgb[0]
    if rgb.dtype in (np.float32, np.float64):
        rgb = (rgb.clip(0, 1) * 255).astype(np.uint8)
    return rgb[..., :3]


def main():
    robot = load_piper(with_collision=True)
    n = robot.num_joints
    n_dense = sum(len(p) for p in robot.collision_positions)
    n_reduced = sum(len(p) for p in robot.self_collision_positions)
    print(f"[boot] Piper has {n} DOF")
    print(f"        dense external model:   {n_dense} spheres (green)")
    print(f"        reduced self-coll model: {n_reduced} spheres (red)")
    print(f"        base self-coll sphere:   1 sphere (blue, r={robot.base_self_collision_radius})")

    # Test poses to sweep
    poses = [
        np.array([0.0, 1.5, -1.5, 0.0, 0.0, 0.0]),       # home (forward)
        np.array([0.0, 0.5, -0.5, 0.0, 0.0, 0.0]),       # extended up
        np.array([0.0, 2.5, -2.0, 0.0, 0.0, 0.0]),       # folded down (interesting for base/wrist)
        np.array([1.2, 1.5, -1.5, 0.0, 0.0, 0.0]),       # rotated yaw
        np.array([0.0, 1.5, -1.5, 1.0, 1.0, 0.0]),       # wrist twist
    ]

    out_dir = Path(__file__).parent
    frames = []

    for idx, q in enumerate(poses):
        # Query BOTH sphere models for this pose
        col_dense = np.asarray(robot.link_collision_data(jnp.asarray(q)))
        col_reduced = np.asarray(robot.link_self_collision_data(jnp.asarray(q)))

        gs.init(backend=gs.gpu, precision="32", logging_level="warning")
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=0.01),
            vis_options=gs.options.VisOptions(
                background_color=(0.95, 0.95, 0.97),
                ambient_light=(0.8, 0.8, 0.8),
                shadow=False,
            ),
            show_viewer=False,
        )
        scene.add_entity(gs.morphs.Plane())
        piper = scene.add_entity(gs.morphs.URDF(file=str(PIPER_URDF), fixed=True))

        # Green: dense external-collision spheres
        for sx, sy, sz, sr in col_dense:
            scene.add_entity(
                gs.morphs.Sphere(
                    radius=float(sr),
                    pos=(float(sx), float(sy), float(sz)),
                    fixed=True, collision=False,
                ),
                surface=gs.surfaces.Default(
                    color=(0.0, 1.0, 0.0, 0.25),
                    roughness=0.4,
                ),
            )

        # Red: reduced self-collision spheres
        for sx, sy, sz, sr in col_reduced:
            scene.add_entity(
                gs.morphs.Sphere(
                    radius=float(sr),
                    pos=(float(sx), float(sy), float(sz)),
                    fixed=True, collision=False,
                ),
                surface=gs.surfaces.Default(
                    color=(1.0, 0.0, 0.0, 0.35),
                    roughness=0.4,
                ),
            )

        # Blue: base self-collision sphere (static in world frame)
        bx, by, bz = robot.base_self_collision_position
        br = robot.base_self_collision_radius
        scene.add_entity(
            gs.morphs.Sphere(
                radius=float(br),
                pos=(float(bx), float(by), float(bz)),
                fixed=True, collision=False,
            ),
            surface=gs.surfaces.Default(
                color=(0.0, 0.3, 1.0, 0.30),
                roughness=0.4,
            ),
        )

        cam = scene.add_camera(res=(1280, 720), pos=(1.0, -1.0, 0.85),
                                lookat=(0.25, 0.0, 0.35), fov=55, GUI=False)
        scene.build()

        q32 = q.astype(np.float32)
        piper.set_dofs_position(torch.tensor(q32, device=gs.device))
        piper.set_dofs_velocity(torch.zeros(n, device=gs.device))
        piper.set_dofs_kp([300.0] * n)
        piper.set_dofs_kv([30.0] * n)
        for _ in range(15):
            piper.control_dofs_position(torch.tensor(q32, device=gs.device))
            scene.step()

        # Capture multiple frames per pose for the MP4
        for _ in range(20):
            piper.control_dofs_position(torch.tensor(q32, device=gs.device))
            scene.step()
            frames.append(_grab(cam))

        still_path = out_dir / f"piper_spheres_dual_pose{idx}.png"
        iio.imwrite(still_path, frames[-1])
        print(f"  [pose {idx}] q = {np.round(q, 2).tolist()}  →  {still_path.name}")

        gs.destroy()

    mp4 = out_dir / "piper_spheres_dual.mp4"
    iio.imwrite(mp4, np.stack(frames), fps=20, codec="libx264")
    print(f"\n[done] wrote {mp4} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
