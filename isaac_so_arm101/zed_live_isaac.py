"""Live ZED-camera viewer in Isaac Lab using a second Omniverse viewport.

Loads ONE Piper (merge_fixed_joints=False so the optical frame survives),
mounts a camera on ``zed_left_camera_frame_optical``, spawns an orange sphere,
and opens a second viewport in the Isaac Sim GUI that renders from the ZED
camera. The default viewport keeps the scene view; the new one shows the
robot's first-person ZED view.

Run::

    uv run python zed_live_isaac.py --enable_cameras

Close the Isaac Sim window to quit.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Live ZED camera viewer in Isaac Lab.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
# camera rendering must be enabled for the second viewport to render
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Everything below runs inside the Omniverse app."""

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.sensors import Camera, CameraCfg
from isaaclab.sim import SimulationCfg, SimulationContext

import omni.ui as ui
from omni.kit.viewport.utility import create_viewport_window

from isaac_so_arm101.robots.piper_description.piper import PIPER_CFG

JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
JOINT_LIMITS = [
    (-2.618, 2.618),   # joint1
    (0.0, 3.14),       # joint2
    (-2.967, 0.0),     # joint3
    (-1.745, 1.745),   # joint4
    (-1.22, 1.22),     # joint5
    (-2.094, 2.094),   # joint6
]

# --- camera intrinsics (match test_zed_camera.py) ----------------------------
CAM_W, CAM_H = 192, 120
FOCAL_LENGTH = 7.34          # cm
HORIZ_APERTURE = 20.955      # mm
CLIP_NEAR, CLIP_FAR = 0.05, 5.0
SPHERE_POS = (0.3, 0.0, 0.4)
SPHERE_RADIUS = 0.03
OPTICAL_FRAME = "zed_left_camera_frame_optical"


def main() -> None:
    sim_cfg = SimulationCfg(dt=1.0 / 60.0, device=args_cli.device)
    sim = SimulationContext(sim_cfg)
    sim.set_camera_view(eye=(1.5, 1.5, 1.5), target=(0.3, 0.0, 0.3))

    sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
    dome = sim_utils.DomeLightCfg(intensity=3000.0, color=(0.9, 0.9, 0.9))
    dome.func("/World/light", dome)

    sphere_cfg = sim_utils.SphereCfg(
        radius=SPHERE_RADIUS,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.5, 0.0)),
    )
    sphere_cfg.func("/World/OrangeSphere", sphere_cfg, translation=SPHERE_POS)

    robot_cfg = PIPER_CFG.copy()
    robot_cfg.prim_path = "/World/Robot"
    robot_cfg.spawn.merge_fixed_joints = False
    robot = Articulation(robot_cfg)

    optical_matches = sim_utils.find_matching_prim_paths(f"/World/Robot/.*{OPTICAL_FRAME}")
    if not optical_matches:
        raise RuntimeError(
            f"'{OPTICAL_FRAME}' not found as a prim — merge_fixed_joints may still be on."
        )
    optical_path = optical_matches[0]
    print(f"[zed_live] mounting camera on: {optical_path}", flush=True)

    cam_cfg = CameraCfg(
        prim_path=f"{optical_path}/front_cam",
        update_period=0.0,
        height=CAM_H,
        width=CAM_W,
        data_types=["rgb", "distance_to_camera"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=FOCAL_LENGTH,
            horizontal_aperture=HORIZ_APERTURE,
            clipping_range=(CLIP_NEAR, CLIP_FAR),
        ),
        offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="ros"),
    )
    camera = Camera(cam_cfg)

    sim.reset()
    dt = sim.get_physics_dt()

    # Second viewport that renders from the ZED camera prim.
    zed_cam_prim = f"{optical_path}/front_cam"
    zed_viewport = create_viewport_window("ZED Left Camera", width=384, height=240)
    zed_viewport.viewport_api.set_active_camera(zed_cam_prim)
    print(f"[zed_live] opened ZED viewport rendering: {zed_cam_prim}", flush=True)

    joint_pos = robot.data.default_joint_pos.clone()
    joint_vel = robot.data.default_joint_vel.clone()
    robot.write_joint_state_to_sim(joint_pos, joint_vel)
    robot.set_joint_position_target(joint_pos)

    # Joint-control sliders. We build one slider per arm joint and write its
    # value into the first 6 entries of the full joint-target tensor each step
    # (so any extra joints — gripper, mimic — keep their defaults).
    slider_window = ui.Window("Joint Control", width=300, height=400)
    sliders = []
    with slider_window.frame:
        with ui.VStack():
            for i, (name, (lo, hi)) in enumerate(zip(JOINT_NAMES, JOINT_LIMITS)):
                ui.Label(f"{name} [{lo:.2f}, {hi:.2f}]")
                slider = ui.FloatSlider(min=lo, max=hi)
                slider.model.set_value(float(robot.data.default_joint_pos[0, i]))
                sliders.append(slider)

    print("[zed_live] streaming — drag the Joint Control sliders. Close Isaac Sim to quit.", flush=True)

    joint_cmd = robot.data.default_joint_pos.clone()

    while simulation_app.is_running():
        for i, s in enumerate(sliders):
            joint_cmd[0, i] = s.model.get_value_as_float()
        robot.set_joint_position_target(joint_cmd)
        robot.write_data_to_sim()
        sim.step()
        robot.update(dt)
        camera.update(dt)


if __name__ == "__main__":
    main()
    simulation_app.close()
