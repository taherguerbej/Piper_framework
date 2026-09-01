"""Throwaway probe: does the RENDER follow the physics link6 pose or the stale USD pose?

`_probe_campose.py` showed the wrist camera's reported `pos_w` equals the USD
`ComputeLocalToWorldTransform` of the prim, which is the SPAWN (all-zero joint)
pose, not the physics pose of `left_link6`. That leaves one question open: does
the RTX render use that same stale transform, or does it use the fabric
transform PhysX writes each step?

Test: hide the ZED housing, then put a RED sphere 0.30 m down the optical axis of
the PHYSICS-derived frame and a WHITE sphere 0.30 m down the optical axis of the
STALE-derived frame. Exactly one of them can be at the image centre.

    .venv/bin/python -u scripts/analysis/_probe_render_frame.py --headless
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--out", type=str, default="outputs/probe_render_frame")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import math
import os

import numpy as np
import torch
from PIL import Image

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.assets import AssetBaseCfg, RigidObject, RigidObjectCfg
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
APERTURE = 20.955
FOCAL = (0.5 * APERTURE) / math.tan(math.radians(55.0))
W, H = 320, 240
R = 0.03

out = os.path.abspath(args_cli.out)
os.makedirs(out, exist_ok=True)


def sphere(colour):
    return sim_utils.SphereCfg(
        radius=R,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=colour, metallic=0.0, roughness=0.9),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
        mass_props=sim_utils.MassPropertiesCfg(mass=1e-4),
    )


@configclass
class S(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2500.0))
    robot = DUAL_PIPER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    wrist_cam = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/left_link6/wrist_cam",
        update_period=0.0, width=W, height=H,
        data_types=["rgb", "distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=FOCAL, horizontal_aperture=APERTURE, clipping_range=(0.01, 20.0)
        ),
        offset=TiledCameraCfg.OffsetCfg(pos=POS, rot=QUAT, convention="ros"),
        debug_vis=False,
    )
    phys_marker = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/PhysMarker",
        spawn=sphere((1.0, 0.0, 0.0)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -50.0)),
    )
    usd_marker = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/UsdMarker",
        spawn=sphere((1.0, 1.0, 1.0)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -50.0)),
    )


sim = SimulationContext(SimulationCfg(dt=1 / 60, device=args_cli.device))
scene = InteractiveScene(S(num_envs=1, env_spacing=4.0))
stage = sim.stage

# Hide the ZED housing VISUAL only, BEFORE sim.reset() (i.e. before the PhysX
# views exist). Touching a `collisions` prim triggers a physics resync that
# invalidates Articulation._root_physx_view; `visuals` is render-only and safe.
hidden = []
for prim in stage.Traverse():
    p = str(prim.GetPath())
    if "left_zed" in p and p.endswith("/visuals") and prim.IsA(UsdGeom.Imageable):
        UsdGeom.Imageable(prim).MakeInvisible()
        hidden.append(p)
print(f"\nhid {len(hidden)} ZED visual prims:")
for p in hidden:
    print("   ", p)

sim.reset()
robot = scene["robot"]
cam = scene["wrist_cam"]

q0 = robot.data.default_joint_pos.clone()
robot.write_joint_state_to_sim(q0, torch.zeros_like(q0))
for _ in range(12):
    robot.set_joint_position_target(q0)
    robot.write_data_to_sim()
    scene.write_data_to_sim()
    sim.step()
    scene.update(sim.get_physics_dt())

# --- the two candidate optical frames ------------------------------------
bid = robot.body_names.index("left_link6")
lp, lq = robot.data.body_pos_w[:, bid, :], robot.data.body_quat_w[:, bid, :]
off_p = torch.tensor([POS], device=lp.device)
off_q = torch.tensor([QUAT], device=lp.device)
phys_p, phys_q = math_utils.combine_frame_transforms(lp, lq, off_p, off_q)

usd_p = cam.data.pos_w.clone()
usd_q = cam.data.quat_w_ros.clone()

print("\nphysics-derived optical origin :", np.round(phys_p[0].cpu().numpy(), 6))
print("sensor-reported optical origin :", np.round(usd_p[0].cpu().numpy(), 6))

for key, p_w, q_w in (("phys_marker", phys_p, phys_q), ("usd_marker", usd_p, usd_q)):
    Rm = math_utils.matrix_from_quat(q_w)[0]
    fwd = Rm @ torch.tensor([0.0, 0.0, 0.30], device=p_w.device)
    tgt = p_w[0] + fwd
    obj: RigidObject = scene[key]
    obj.write_root_pose_to_sim(
        torch.cat([tgt, torch.tensor([1.0, 0.0, 0.0, 0.0], device=tgt.device)]).unsqueeze(0)
    )
    print(f"{key:11s} world pos = {np.round(tgt.cpu().numpy(), 6)}")

for _ in range(8):
    robot.set_joint_position_target(q0)
    robot.write_data_to_sim()
    scene.write_data_to_sim()
    sim.step()
    scene.update(sim.get_physics_dt())

rgb = cam.data.output["rgb"][0].cpu().numpy()[..., :3].astype(np.uint8)
depth = cam.data.output["distance_to_image_plane"][0, ..., 0].cpu().numpy()
Image.fromarray(rgb).save(f"{out}/probe_rgb.png")

cu, cv = W // 2, H // 2
patch = rgb[cv - 3:cv + 4, cu - 3:cu + 4].reshape(-1, 3).mean(axis=0)
print(f"\ncentre 7x7 mean RGB = {np.round(patch, 1)}   depth@centre = {depth[cv, cu]:.4f} m")
r, g, b = patch
if r > 120 and g < 80 and b < 80:
    print("VERDICT: RED at centre -> the render uses the PHYSICS link6 pose "
          "(cam.data.pos_w is stale, the image is not).")
elif r > 150 and g > 150 and b > 150:
    print("VERDICT: WHITE at centre -> the render uses the STALE USD pose "
          "(the camera does not follow the arm at all).")
else:
    print("VERDICT: inconclusive from the centre pixel — look at probe_rgb.png.")

# where does each marker project, per its own frame? both should be (160,120)
print(f"\nimage saved: {out}/probe_rgb.png")
uniq, cnt = np.unique(rgb.reshape(-1, 3), axis=0, return_counts=True)
order = np.argsort(-cnt)[:8]
print("dominant colours in frame:")
for i in order:
    print(f"   {uniq[i]}  {cnt[i] / (W * H):6.1%}")

# simulation_app.close() can hang for minutes holding the GPU; hard-exit instead.
import sys

sys.stdout.flush()
os._exit(0)
