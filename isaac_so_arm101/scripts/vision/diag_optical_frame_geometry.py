"""Where does the analytic optical frame actually sit relative to the arm?

Renders nothing — runs on the camera-free v3 task, so it starts in seconds. For
each robot link it reports the link origin expressed in the LEFT optical frame
(+Z forward out of the lens, +X right, +Y down), sorted by forward distance.

Purpose: `ZED_OPTICAL_OFFSET_POS/QUAT` is the constant the v3 reward and the
`left_camera_frame_pose` observation are built on, but nothing had ever mounted
a real camera prim there. Once one is mounted, ~48% of every frame is filled by
geometry at a fixed 0.0285 m. This names what that geometry is, and shows how
the analytic frame compares with the URDF's own ZED mount chain.

    .venv/bin/python -u scripts/vision/diag_optical_frame_geometry.py
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Locate the optical frame among the arm links.")
parser.add_argument("--steps", type=int, default=5)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import math

import gymnasium as gym
import numpy as np
import torch

import isaac_so_arm101.tasks  # noqa: F401
import isaac_so_arm101.training.mdp as teacher_mdp
import isaaclab.utils.math as math_utils
import isaaclab_tasks  # noqa: F401
from isaac_so_arm101.perception import geometry
from isaac_so_arm101.training.dual_piper_teacher_env_cfg import (
    ZED_OPTICAL_OFFSET_POS,
    ZED_OPTICAL_OFFSET_QUAT,
)
from isaaclab_tasks.utils import load_cfg_from_registry

V3_TASK = "Isaac-Dual-Piper-Teacher-Reach-v0"


def main():
    cfg = load_cfg_from_registry(V3_TASK, "env_cfg_entry_point")
    cfg.scene.num_envs = 2
    env = gym.make(V3_TASK, cfg=cfg)
    u = env.unwrapped
    env.reset()
    for _ in range(args_cli.steps):
        env.step(torch.zeros(u.num_envs, 12, device=u.device))

    robot = u.scene["robot"]
    names = robot.data.body_names
    pos_w = robot.data.body_pos_w  # (N, B, 3)

    opt_pos, opt_quat = teacher_mdp.dual_piper_teacher_obs._optical_frame_world_pose(
        u, "left_link6", ZED_OPTICAL_OFFSET_POS, ZED_OPTICAL_OFFSET_QUAT
    )
    R = math_utils.matrix_from_quat(opt_quat)  # (N, 3, 3)

    e = 0
    rel = torch.einsum("ij,bj->bi", R[e].T, pos_w[e] - opt_pos[e])  # (B, 3) in optical frame

    print("\n" + "=" * 78)
    print("ROBOT LINK ORIGINS IN THE LEFT OPTICAL FRAME (+Z forward, +X right, +Y down)")
    print("=" * 78)
    print(f"{'link':34s} {'X(right)':>9s} {'Y(down)':>9s} {'Z(fwd)':>9s} {'range':>8s} {'off-axis':>9s}")
    order = torch.argsort(rel[:, 2], descending=False)
    for b in order.tolist():
        x, y, z = (float(v) for v in rel[b])
        rng = math.sqrt(x * x + y * y + z * z)
        ang = math.degrees(math.acos(max(-1.0, min(1.0, z / max(rng, 1e-9)))))
        flag = ""
        if 0.0 < z < 0.12 and rng < 0.15:
            flag = "  <-- in front of the lens, within 15 cm"
        print(f"{names[b]:34s} {x:9.4f} {y:9.4f} {z:9.4f} {rng:8.4f} {ang:8.1f}{flag}")

    # How the analytic constant compares with the URDF's own mount chain.
    print("\n" + "=" * 78)
    print("ANALYTIC CONSTANT vs URDF ZED MOUNT CHAIN (both relative to left_link6)")
    print("=" * 78)
    print(f"  analytic ZED_OPTICAL_OFFSET_POS  = {ZED_OPTICAL_OFFSET_POS}")
    print(f"  analytic ZED_OPTICAL_OFFSET_QUAT = {ZED_OPTICAL_OFFSET_QUAT}")
    print("  (Since the 2026-08-14 mount fix the URDF chain and this constant AGREE,")
    print("   to 0.0026 mm and 0.00035 deg. The old note here — chain at")
    print("   pos=(-0.0795, 0.0054, 0.061), 'the chain includes the optical-axis swap,")
    print("   the constant does not' — described the PRE-fix chain and had the blame")
    print("   backwards: the missing -1.5708 pitch was in left_zed_mount_joint, not in")
    print("   the constant, whose pure Rz(-45 deg) puts +Z on link6 +Z correctly.)")

    # Where do the URDF's own ZED frames sit relative to our analytic frame?
    for nm in names:
        if "zed" in nm.lower():
            b = names.index(nm)
            x, y, z = (float(v) for v in rel[b])
            print(f"  URDF link {nm:34s} in analytic optical frame: "
                  f"x={x:+.4f} y={y:+.4f} z={z:+.4f}")

    # Sanity: the two repo sources for the constant agree.
    p, q = geometry.matrix_to_pose(geometry.T_link6_optical())
    print(f"\n  geometry.T_link6_optical() pos={np.array2string(p, precision=6)} "
          f"quat={np.array2string(q, precision=6)}")

    env.close()


try:
    main()
except Exception:
    import traceback

    traceback.print_exc()
finally:
    simulation_app.close()
