"""Standalone ZED-camera smoke test.

Loads ONE Piper, mounts a camera on the URDF's ``zed_left_camera_frame_optical``,
spawns a single orange sphere in front of the robot, steps the sim a few times,
then saves the RGB + depth frames and prints diagnostics.

No RL, no policy, no training. Run with::

    .venv/bin/python test_zed_camera.py --headless --enable_cameras

The robot is imported with ``merge_fixed_joints=False`` so the ZED optical frame
survives as a real prim (the production config merges fixed joints, which is why
its camera is mounted on ``link6`` with a hand-composed offset instead).
"""

"""Launch Isaac Sim first."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="ZED camera smoke test.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
# this test is meaningless without rendered cameras
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Everything below runs inside the Omniverse app."""

import math

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.sensors import Camera, CameraCfg
from isaaclab.sim import SimulationCfg, SimulationContext

from isaac_so_arm101.robots.piper_description.piper import PIPER_CFG

# --- camera intrinsics --------------------------------------------------------
CAM_W, CAM_H = 192, 120
FOCAL_LENGTH = 7.34          # cm
HORIZ_APERTURE = 20.955      # mm (Isaac default); HFOV = 2*atan(aperture/(2*focal))
CLIP_NEAR, CLIP_FAR = 0.05, 5.0
SPHERE_POS = (0.3, 0.0, 0.4)
SPHERE_RADIUS = 0.03
OPTICAL_FRAME = "zed_left_camera_frame_optical"

OUT_RGB = "/tmp/isaac_zed_rgb.png"
OUT_DEPTH = "/tmp/isaac_zed_depth.png"
RESULT_TXT = "/tmp/isaac_zed_result.txt"


def hfov_deg(focal: float, aperture: float) -> float:
    return math.degrees(2.0 * math.atan(aperture / (2.0 * focal)))


def main() -> None:
    # ------------------------------------------------------------------ sim ----
    sim_cfg = SimulationCfg(dt=1.0 / 60.0, device=args_cli.device)
    sim = SimulationContext(sim_cfg)
    sim.set_camera_view(eye=(1.5, 1.5, 1.5), target=(0.3, 0.0, 0.3))

    # ground + light so the orange material is actually lit
    sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=3000.0, color=(0.9, 0.9, 0.9)).func(
        "/World/light", sim_utils.DomeLightCfg(intensity=3000.0, color=(0.9, 0.9, 0.9))
    )

    # ----------------------------------------------------------- orange ball ---
    # static, visual-only sphere (no physics needed — it just sits there)
    sphere_cfg = sim_utils.SphereCfg(
        radius=SPHERE_RADIUS,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.5, 0.0)),
    )
    sphere_cfg.func("/World/OrangeSphere", sphere_cfg, translation=SPHERE_POS)

    # ---------------------------------------------------------------- robot ----
    # copy PIPER_CFG but keep fixed joints so the optical frame stays a prim
    robot_cfg = PIPER_CFG.copy()
    robot_cfg.prim_path = "/World/Robot"
    robot_cfg.spawn.merge_fixed_joints = False
    robot = Articulation(robot_cfg)  # spawns the prims onto the stage now

    # discover the optical frame's real prim path (no guessing)
    zed_prims = sim_utils.find_matching_prim_paths("/World/Robot/.*[Zz]ed.*")
    print("\n[discover] ZED-related prims under /World/Robot:")
    for p in zed_prims:
        print(f"    {p}")
    optical_matches = sim_utils.find_matching_prim_paths(f"/World/Robot/.*{OPTICAL_FRAME}")
    if not optical_matches:
        raise RuntimeError(
            f"'{OPTICAL_FRAME}' not found as a prim. merge_fixed_joints may still be on, "
            "or the URDF link name changed."
        )
    optical_path = optical_matches[0]
    print(f"[discover] using optical frame: {optical_path}\n")

    # ---------------------------------------------------------------- camera ---
    # The optical frame is already in ROS optical convention (+Z out of the lens),
    # so convention="ros" + identity offset makes the camera look down that frame's +Z.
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

    # ------------------------------------------------------------------ run ----
    sim.reset()
    dt = sim.get_physics_dt()
    # hold the default joint pose so the arm doesn't flop under gravity
    joint_pos = robot.data.default_joint_pos.clone()
    joint_vel = robot.data.default_joint_vel.clone()
    robot.write_joint_state_to_sim(joint_pos, joint_vel)
    robot.set_joint_position_target(joint_pos)

    for _ in range(10):
        robot.set_joint_position_target(joint_pos)
        robot.write_data_to_sim()
        sim.step()
        robot.update(dt)
        camera.update(dt)

    # ------------------------------------------------------------- read data ---
    rgb = camera.data.output["rgb"]                       # (1, H, W, 3 or 4) uint8
    depth = camera.data.output["distance_to_camera"]      # (1, H, W, 1) float
    cam_pos = camera.data.pos_w[0].cpu().numpy()
    cam_quat = camera.data.quat_w_ros[0].cpu().numpy()

    rgb0 = rgb[0, ..., :3].to(torch.uint8).cpu().numpy()  # (H, W, 3)
    depth0 = depth[0, ..., 0].cpu().numpy()               # (H, W)

    # orange mask — identical thresholds to mdp/visual_obs.py
    r, g, b = rgb0[..., 0].astype(int), rgb0[..., 1].astype(int), rgb0[..., 2].astype(int)
    mask = (r > 150) & (g > 60) & (g < 170) & (b < 60) & (r > g)
    n_orange = int(mask.sum())

    finite = np.isfinite(depth0)
    d_valid = depth0[finite & (depth0 < CLIP_FAR)]

    # ---------------------------------------------------------------- save -----
    from PIL import Image

    Image.fromarray(rgb0, mode="RGB").save(OUT_RGB)
    # normalise depth to 0..255 over the valid range for a viewable grayscale png
    d_vis = np.where(finite, np.clip(depth0, CLIP_NEAR, CLIP_FAR), CLIP_FAR)
    d_norm = ((d_vis - CLIP_NEAR) / (CLIP_FAR - CLIP_NEAR) * 255.0).astype(np.uint8)
    Image.fromarray(d_norm, mode="L").save(OUT_DEPTH)

    # camera forward axis in world frame. quat_w_ros is (w,x,y,z), ros convention
    # (+Z out of the lens), so the forward direction is R(quat) @ [0,0,1].
    def quat_to_matrix(q):
        w, x, y, z = q
        return np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ])

    R = quat_to_matrix(cam_quat)
    fwd = R @ np.array([0.0, 0.0, 1.0])   # ros forward = +Z
    rel = np.array(SPHERE_POS) - cam_pos
    rel_dir = rel / (np.linalg.norm(rel) + 1e-9)
    angle_to_sphere = math.degrees(math.acos(np.clip(np.dot(fwd, rel_dir), -1.0, 1.0)))

    # ------------------------------------------------------------- report ------
    lines = []
    lines.append("=" * 64)
    lines.append("ZED CAMERA SMOKE TEST — RESULTS")
    lines.append("=" * 64)
    lines.append(f"camera resolution      : {CAM_W} x {CAM_H}  (W x H)")
    lines.append(f"configured HFOV        : {hfov_deg(FOCAL_LENGTH, HORIZ_APERTURE):.1f} deg "
                 f"(focal={FOCAL_LENGTH}cm, aperture={HORIZ_APERTURE}mm)")
    lines.append(f"clipping range         : {CLIP_NEAR} .. {CLIP_FAR} m")
    lines.append(f"rgb image shape        : {tuple(rgb0.shape)}  dtype={rgb0.dtype}")
    lines.append(f"depth image shape      : {tuple(depth0.shape)}  dtype={depth0.dtype}")
    if d_valid.size:
        lines.append(f"depth min / max (valid): {d_valid.min():.3f} / {d_valid.max():.3f} m  "
                     f"({d_valid.size} valid px)")
    else:
        lines.append("depth min / max (valid): no finite in-range pixels")
    lines.append(f"camera world position  : [{cam_pos[0]:+.3f}, {cam_pos[1]:+.3f}, {cam_pos[2]:+.3f}]")
    lines.append(f"camera forward (+Z,ros): [{fwd[0]:+.3f}, {fwd[1]:+.3f}, {fwd[2]:+.3f}]")
    lines.append(f"sphere world position  : {list(SPHERE_POS)}")
    lines.append(f"sphere - camera (world): [{rel[0]:+.3f}, {rel[1]:+.3f}, {rel[2]:+.3f}]  "
                 f"|dist|={np.linalg.norm(rel):.3f} m")
    lines.append(f"angle(forward, sphere) : {angle_to_sphere:.1f} deg  "
                 f"(< {hfov_deg(FOCAL_LENGTH, HORIZ_APERTURE)/2:.0f} deg ~ in frame)")
    lines.append("-" * 64)
    lines.append(f"SPHERE VISIBLE         : {'YES' if n_orange > 0 else 'NO'}  "
                 f"({n_orange} orange px)")
    if n_orange > 0:
        ys, xs = np.where(mask)
        lines.append(f"orange centroid (px)   : x={xs.mean():.1f}, y={ys.mean():.1f}  "
                     f"(image center {CAM_W/2:.0f}, {CAM_H/2:.0f})")
        lines.append(f"depth at sphere        : {depth0[mask][np.isfinite(depth0[mask])].mean():.3f} m")
    lines.append("-" * 64)
    lines.append(f"saved RGB   -> {OUT_RGB}")
    lines.append(f"saved depth -> {OUT_DEPTH}")
    lines.append("=" * 64)

    report = "\n".join(lines)
    # Isaac Sim swallows stdout, so persist the report to a file as well.
    with open(RESULT_TXT, "w") as f:
        f.write(report + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()
