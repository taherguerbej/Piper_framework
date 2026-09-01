"""TEST 1 step 6 — the LIVE intrinsics check, run against the TRAINING cfg's own camera.

`p3_isaac_replication.py` performs this check on a camera it declares itself from
`labels.HALF_FOV_DEG` and `labels.IMAGE_WIDTH/HEIGHT`. That proves the labeller agrees with
a camera built from the labeller's constants -- it cannot detect the §3 split, because the
training env cfg is never consulted. This builds the camera from
`DualPiperVisionEnvCfg().scene.wrist_cam` -- the object the trainer would actually spawn --
so the split is exactly what it measures.

Run once per src tree (98x70 and 154x112). Renders only; writes nothing outside --out.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--src", required=True)
parser.add_argument("--frames", type=int, default=5)
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import TiledCamera  # noqa: E402
from isaaclab.sim import RenderCfg, SimulationCfg, SimulationContext  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from pxr import UsdGeom  # noqa: E402

sys.path.insert(0, str(Path(args_cli.src).resolve()))

from isaac_so_arm101.perception import labels  # noqa: E402
from isaac_so_arm101.robots.dual_piper import DUAL_PIPER_CFG  # noqa: E402
from isaac_so_arm101.training import dual_piper_vision_env_cfg as V  # noqa: E402

VIS = V.DualPiperVisionEnvCfg()
CAM_CFG = VIS.scene.wrist_cam          # THE object the trainer spawns
DEPTH = "distance_to_image_plane"


@configclass
class SceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light",
                         spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0))
    robot = DUAL_PIPER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    wrist_cam = CAM_CFG


def main() -> None:
    sim = SimulationContext(SimulationCfg(dt=1.0 / 60.0, device=args_cli.device,
                                          render=RenderCfg(antialiasing_mode="Off")))
    scene = InteractiveScene(SceneCfg(num_envs=1, env_spacing=4.0))
    p = sim.stage.GetPrimAtPath("/World/envs/env_0/Robot/left_zed_camera_center/visuals")
    if p.IsValid():
        UsdGeom.Imageable(p).MakeInvisible()
    sim.reset()
    cam: TiledCamera = scene["wrist_cam"]
    robot = scene["robot"]
    q0 = robot.data.default_joint_pos.clone()
    robot.write_joint_state_to_sim(q0, torch.zeros_like(q0))
    dt = sim.get_physics_dt()
    Ks = []
    for _ in range(args_cli.frames):
        robot.set_joint_position_target(q0)
        robot.write_data_to_sim()
        scene.write_data_to_sim()
        sim.step()
        scene.update(dt)
        sim.render()
        cam.update(dt, force_recompute=True)
        Ks.append(cam.data.intrinsic_matrices[0].double().cpu().numpy())

    K_live = Ks[-1]
    K_expect = labels.default_intrinsics()
    dK = float(np.abs(K_live - K_expect).max())
    rgb_shape = tuple(cam.data.output["rgb"].shape)
    depth_shape = tuple(cam.data.output[DEPTH].shape)

    # Is focal_length SOLVED or hand-set?  Recompute it from the reward's half-FOV.
    half_fov = VIS.rewards.left_camera_pointing.params["half_fov_deg"]
    solved = V._focal_length_for_half_fov(half_fov, V.CAMERA_HORIZONTAL_APERTURE)
    fl = CAM_CFG.spawn.focal_length
    v_half = float(np.degrees(np.arctan((0.5 * CAM_CFG.height) / K_live[1, 1])))

    print("=" * 92)
    print(f"TEST 1 step 6 — LIVE K from DualPiperVisionEnvCfg.scene.wrist_cam   src={args_cli.src}")
    print("=" * 92)
    print(f"  cfg resolution ............. {CAM_CFG.width} x {CAM_CFG.height}")
    print(f"  rgb buffer ................. {rgb_shape}     depth {depth_shape}")
    print(f"  half_fov_deg (from reward) . {half_fov}")
    print(f"  focal_length in cfg ........ {fl!r}")
    print(f"  _focal_length_for_half_fov . {solved!r}   SOLVED: {fl == solved}")
    print(f"  K_live   fx {K_live[0,0]:.4f}  fy {K_live[1,1]:.4f}  "
          f"cx {K_live[0,2]:.4f}  cy {K_live[1,2]:.4f}")
    print(f"  K_expect fx {K_expect[0,0]:.4f}  fy {K_expect[1,1]:.4f}  "
          f"cx {K_expect[0,2]:.4f}  cy {K_expect[1,2]:.4f}   (labels.default_intrinsics)")
    print(f"  max|dK| .................... {dK:.5f}")
    print(f"  K stable across {len(Ks)} frames: "
          f"{all(np.array_equal(k, Ks[0]) for k in Ks)}")
    print(f"  derived VERTICAL half-FOV .. {v_half:.4f} deg")
    print(f"  VERDICT .................... {'PASS  max|dK| = 0' if dK == 0.0 else 'FAIL' }")
    json.dump({"src": args_cli.src, "width": CAM_CFG.width, "height": CAM_CFG.height,
               "K_live": K_live.tolist(), "K_expect": K_expect.tolist(), "max_dK": dK,
               "focal_length": fl, "focal_length_solved": solved,
               "is_solved": bool(fl == solved), "rgb_shape": list(rgb_shape),
               "vertical_half_fov_deg": v_half}, open(args_cli.out, "w"), indent=2)


if __name__ == "__main__":
    try:
        main()
    finally:
        sys.stdout.flush()
        import os
        os._exit(0)
