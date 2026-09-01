"""Throwaway probe: why do the sensor pose and link6 x offset disagree?"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np
import torch

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.utils import configclass
from pxr import UsdGeom

from isaac_so_arm101.robots.dual_piper import DUAL_PIPER_CFG

# The dual_piper.urdf-composed left-lens optical frame. Updated 2026-08-14 when the
# missing -90 deg pitch was restored to left_zed_mount_joint; now equal to
# ZED_OPTICAL_OFFSET_POS/QUAT. Pre-flip these were
# (-0.079498, 0.005355, 0.061) / (0.653282, -0.653282, 0.270597, -0.270597).
POS = (-0.08374, 0.001113, 0.035)
QUAT = (0.92388, 0.0, 0.0, -0.382683)


@configclass
class S(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2500.0))
    robot = DUAL_PIPER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    wrist_cam = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/left_link6/wrist_cam",
        update_period=0.0, width=64, height=64,
        data_types=["rgb"],
        update_latest_camera_pose=True,
        spawn=sim_utils.PinholeCameraCfg(),
        offset=TiledCameraCfg.OffsetCfg(pos=POS, rot=QUAT, convention="ros"),
    )


sim = SimulationContext(SimulationCfg(dt=1 / 60, device=args_cli.device))
scene = InteractiveScene(S(num_envs=1, env_spacing=4.0))
sim.reset()
robot = scene["robot"]
cam = scene["wrist_cam"]

q0 = robot.data.default_joint_pos.clone()
robot.write_joint_state_to_sim(q0, torch.zeros_like(q0))

print("\nbody_names:", robot.body_names)
print("env_origins:", scene.env_origins.cpu().numpy())

for i in range(12):
    robot.set_joint_position_target(q0)
    robot.write_data_to_sim()
    scene.write_data_to_sim()
    sim.step()
    scene.update(sim.get_physics_dt())

bid = robot.body_names.index("left_link6")
lp = robot.data.body_pos_w[:, bid, :]
lq = robot.data.body_quat_w[:, bid, :]
cp, cq = math_utils.combine_frame_transforms(
    lp, lq,
    torch.tensor([POS], device=lp.device), torch.tensor([QUAT], device=lp.device),
)

print("\nlink6 pos_w      :", np.round(lp[0].cpu().numpy(), 6))
print("link6 quat_w     :", np.round(lq[0].cpu().numpy(), 6))
print("computed cam pos :", np.round(cp[0].cpu().numpy(), 6))
print("sensor pos_w     :", np.round(cam.data.pos_w[0].cpu().numpy(), 6))
print("sensor quat_ros  :", np.round(cam.data.quat_w_ros[0].cpu().numpy(), 6))
print("sensor quat_world:", np.round(cam.data.quat_w_world[0].cpu().numpy(), 6))
print("sensor quat_gl   :", np.round(cam.data.quat_w_opengl[0].cpu().numpy(), 6))
print("computed quat    :", np.round(cq[0].cpu().numpy(), 6))

# What does the USD stage say the camera prim's world transform is?
stage = sim.stage
for p in stage.Traverse():
    path = str(p.GetPath())
    if path.endswith("wrist_cam") or ("left_link6" in path and p.GetTypeName() == "Xform"):
        try:
            m = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0)
            t = m.ExtractTranslation()
            print(f"  USD {path:60s} world_t = ({t[0]:.6f}, {t[1]:.6f}, {t[2]:.6f})")
        except Exception as e:
            print(f"  USD {path}: {e}")

simulation_app.close()
