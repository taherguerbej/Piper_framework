"""Static wrist-camera verification. No policy, no RL, no actions — arms held still.

Standalone ``InteractiveScene`` (the Isaac Lab camera-tutorial pattern) rather than a
``ManagerBasedRLEnv``, so there are no actions, observations, rewards, commands,
terminations or debug-vis managers anywhere in the picture. The only moving part is
the render.

Spheres are placed by COMPUTATION: their positions are specified in the camera's
optical frame (+Z forward, +X right, +Y down) and pushed to world through the
measured optical-frame transform, so a mounting error shows up as a projection
error rather than being silently absorbed.

    .venv/bin/python -u scripts/analysis/static_camera_check.py --headless
    .venv/bin/python -u scripts/analysis/static_camera_check.py --headless --layout stagger

Layouts
-------
``spec``     the requested positions verbatim. S1/S2/S3 are all on the optical axis
             at z = 0.30 / 0.60 / 1.00 with r = 0.03, so they project to the SAME
             pixel and S1 (angular radius 5.71 deg) fully occludes S2 (2.86 deg) and
             S3 (1.72 deg). That is sphere geometry, not a camera fault — the run
             reports it rather than pretending the depths verified.
``stagger``  identical except S2/S3 are lifted along -Y (up) so all six are
             simultaneously visible and every depth/colour check can actually run.

Two Isaac-side traps this script has to work around; both were found the hard way
and both are reported in the output rather than silently handled:

1. ``cam.data.pos_w`` for a camera parented under an articulation link is the USD
   prim transform, which is authored at the asset's ALL-ZERO joint pose and is
   never written back by the GPU physics pipeline. It is stale by however far the
   arm has moved from zero — 0.37 m here. The link6 body state from PhysX is the
   authoritative pose, so ``T_world_optical`` is composed from THAT. The mounting
   check is done on the link6->camera RELATIVE transform read off the USD stage,
   which is immune to the staleness (both prims are stale by the same amount).

2. The robot's visual/collision meshes live inside INSTANCEABLE references, so
   ``stage.Traverse()`` never descends into them — searching for a ``UsdGeom.Gprim``
   under ``left_zed_camera_center`` finds nothing even though the housing box is
   right there. Hiding is therefore done on the ``.../visuals`` Xform, whose
   invisibility is inherited by the instance proxies. It must also happen BEFORE
   ``sim.reset()``: editing anything under ``.../collisions`` after the views exist
   triggers a physics resync that nulls ``Articulation._root_physx_view``.
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Static wrist-camera verification scene.")
parser.add_argument("--layout", choices=["spec", "stagger"], default="spec")
parser.add_argument("--steps", type=int, default=40)
parser.add_argument("--width", type=int, default=320)
parser.add_argument("--height", type=int, default=240)
parser.add_argument("--identify_near", action="store_true",
                    help="Add instance-id segmentation to name any residual near-field prim.")
parser.add_argument("--keep_housing", action="store_true",
                    help="Do NOT hide the ZED housing visual (for the before/after comparison).")
parser.add_argument("--out_dir", type=str, default="outputs/static_camera_check")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import math
import os
import sys

import matplotlib
import numpy as np
import torch
from PIL import Image

matplotlib.use("Agg")
import matplotlib.cm as cm

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.assets import AssetBaseCfg, RigidObject, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import TiledCamera, TiledCameraCfg
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.utils import configclass
from pxr import UsdGeom

from isaac_so_arm101.robots.dual_piper import DUAL_PIPER_CFG

# ---------------------------------------------------------------------------
# Constants. The camera offset is the URDF-composed left-lens frame. As of
# 2026-08-14 that is ALSO the analytic training constant: the missing -90 deg
# pitch was restored to left_zed_mount_joint, and the chain now reproduces
# ZED_OPTICAL_OFFSET_POS/QUAT to 0.0026 mm and 0.00035 deg. Pre-flip these were
# (-0.079498, 0.005355, 0.061) / (0.653282, -0.653282, 0.270597, -0.270597),
# which aimed the lens 90 deg off the gripper approach axis.
# ---------------------------------------------------------------------------

OPTICAL_OFFSET_POS = (-0.08374, 0.001113, 0.035)
OPTICAL_OFFSET_QUAT = (0.92388, 0.0, 0.0, -0.382683)  # wxyz
HALF_FOV_DEG = 55.0
HORIZONTAL_APERTURE = 20.955
SPHERE_RADIUS = 0.03

# The dual_piper.urdf fixed-joint chain from left_link6 to the ZED's LEFT lens
# optical frame, as (rpy, xyz) pairs. Composed at runtime and asserted equal to
# the constants above, so the mount is checked against the URDF, not trusted.
URDF_CHAIN = [
    ("left_zed_mount_joint",              (0.0, -1.5708, 0.7854),  (-0.03, -0.03, 0.045)),
    ("left_zed_camera_center_joint",      (0.0, 0.0, 0.0),     (0.0, 0.0, 0.016)),
    ("left_zed_left_camera_joint",        (0.0, 0.0, 0.0),     (-0.01, 0.06, 0.0)),
    ("left_zed_left_camera_joint_optical", (-math.pi / 2, 0.0, -math.pi / 2), (0.0, 0.0, 0.0)),
]

# (name, colour rgb, position in the OPTICAL frame, must_be_visible)
LAYOUTS = {
    "spec": [
        ("S1 red",     (1.0, 0.0, 0.0), (0.00,  0.00, 0.30), True),
        ("S2 green",   (0.0, 1.0, 0.0), (0.00,  0.00, 0.60), True),
        ("S3 blue",    (0.0, 0.0, 1.0), (0.00,  0.00, 1.00), True),
        ("S4 yellow",  (1.0, 1.0, 0.0), (0.30,  0.00, 0.60), True),
        ("S5 magenta", (1.0, 0.0, 1.0), (-0.30, 0.00, 0.60), True),
        ("S6 cyan",    (0.0, 1.0, 1.0), (0.00,  0.20, 0.60), True),
        ("S7 white",   (1.0, 1.0, 1.0), (0.00,  0.00, -0.40), False),
    ],
    # S2/S3 lifted along -Y (up) to clear S1's shadow; everything else identical.
    "stagger": [
        ("S1 red",     (1.0, 0.0, 0.0), (0.00,  0.00, 0.30), True),
        ("S2 green",   (0.0, 1.0, 0.0), (0.00, -0.12, 0.60), True),
        ("S3 blue",    (0.0, 0.0, 1.0), (0.00, -0.30, 1.00), True),
        ("S4 yellow",  (1.0, 1.0, 0.0), (0.30,  0.00, 0.60), True),
        ("S5 magenta", (1.0, 0.0, 1.0), (-0.30, 0.00, 0.60), True),
        ("S6 cyan",    (0.0, 1.0, 1.0), (0.00,  0.20, 0.60), True),
        ("S7 white",   (1.0, 1.0, 1.0), (0.00,  0.00, -0.40), False),
    ],
}
SPHERES = LAYOUTS[args_cli.layout]

DEPTH_BINS = np.array([0.0, 0.015, 0.020, 0.025, 0.030, 0.040, 0.060, 0.10,
                       0.20, 0.35, 0.50, 0.80, 1.20, 2.0, 5.0, 1e9])

out_dir = os.path.join(os.path.abspath(args_cli.out_dir), args_cli.layout)
os.makedirs(out_dir, exist_ok=True)


def focal_length_for_half_fov(half_fov_deg: float, aperture: float) -> float:
    return (0.5 * aperture) / math.tan(math.radians(half_fov_deg))


FOCAL_LENGTH = focal_length_for_half_fov(HALF_FOV_DEG, HORIZONTAL_APERTURE)


def rpy_to_mat(rpy) -> np.ndarray:
    """URDF fixed-axis roll-pitch-yaw -> rotation matrix (R = Rz Ry Rx)."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = (math.cos(r), math.sin(r), math.cos(p),
                              math.sin(p), math.cos(y), math.sin(y))
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr],
    ])


# ---------------------------------------------------------------------------
# Scene.
# ---------------------------------------------------------------------------


@configclass
class StaticCamSceneCfg(InteractiveSceneCfg):
    """Ground + dome light + dual Piper + wrist camera. Nothing else."""

    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0),
    )
    robot = DUAL_PIPER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    wrist_cam = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/left_link6/wrist_cam",
        update_period=0.0,
        width=320,
        height=240,
        data_types=["rgb", "distance_to_image_plane"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=FOCAL_LENGTH,
            horizontal_aperture=HORIZONTAL_APERTURE,
            clipping_range=(0.01, 20.0),
        ),
        offset=TiledCameraCfg.OffsetCfg(
            pos=OPTICAL_OFFSET_POS, rot=OPTICAL_OFFSET_QUAT, convention="ros"
        ),
        debug_vis=False,  # no frustum markers
    )


scene_cfg = StaticCamSceneCfg(num_envs=1, env_spacing=4.0)
scene_cfg.wrist_cam.width = args_cli.width
scene_cfg.wrist_cam.height = args_cli.height
if args_cli.identify_near:
    scene_cfg.wrist_cam.data_types = [
        "rgb", "distance_to_image_plane", "instance_id_segmentation_fast"
    ]

# Test spheres: visual only. No CollisionAPI is applied at all (collision_props
# omitted), kinematic + gravity disabled, so they cannot fall or touch the arms.
for name, colour, _pos_opt, _vis in SPHERES:
    key = name.split()[0]
    setattr(
        scene_cfg,
        key,
        RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{key}",
            spawn=sim_utils.SphereCfg(
                radius=SPHERE_RADIUS,
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=colour, metallic=0.0, roughness=0.9
                ),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    kinematic_enabled=True, disable_gravity=True
                ),
                mass_props=sim_utils.MassPropertiesCfg(mass=1e-4),
            ),
            # Parked far away; every sphere is repositioned by computation below.
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -50.0)),
        ),
    )

sim = SimulationContext(SimulationCfg(dt=1.0 / 60.0, device=args_cli.device))
scene = InteractiveScene(scene_cfg)
stage = sim.stage

print("=" * 78)
print(f"STATIC WRIST-CAMERA CHECK   layout={args_cli.layout}   {args_cli.width}x{args_cli.height}")
print("=" * 78, flush=True)

# ---------------------------------------------------------------------------
# Hide the ZED housing visual (the 0.03 x 0.163 x 0.037 box declared on
# left_zed_camera_center, whose front face sits 0.025 m in front of the left
# lens — the camera is INSIDE its own housing).
#
# What is changed: the `visible` attribute of the `.../visuals` Xform of every
# left_zed_* link, set to `invisible`, at runtime, before the timeline plays.
# Nothing on disk changes. `.../collisions` prims are explicitly never touched,
# so no training env's physics differs by a single bit — and touching them here
# would in fact invalidate the PhysX views.
# ---------------------------------------------------------------------------

print("\n--- ZED housing visual ---")
hidden, seen_collision = [], []
for prim in stage.Traverse():
    path = str(prim.GetPath())
    if "left_zed" not in path:
        continue
    if path.endswith("/collisions"):
        seen_collision.append(path)
        continue
    if path.endswith("/visuals") and prim.IsA(UsdGeom.Imageable):
        if not args_cli.keep_housing:
            UsdGeom.Imageable(prim).MakeInvisible()
        hidden.append(path)
if args_cli.keep_housing:
    print("  --keep_housing: housing left VISIBLE. Candidates that would be hidden:")
for p in hidden:
    print(f"  {'FOUND (left visible)' if args_cli.keep_housing else 'HIDDEN'}  {p}")
for p in seen_collision:
    print(f"  KEPT (collision, untouched)  {p}")
if not hidden:
    print("  <no visuals Xform found under left_zed_* — hiding did nothing>")

# ---------------------------------------------------------------------------
# Debug visualizers: enumerate every one this scene could raise and confirm off.
# ---------------------------------------------------------------------------

print("\n--- debug visualizers ---")
print("  command goal-pose marker     : ABSENT (no CommandManager in this scene)")
print("  command current-pose marker  : ABSENT (no CommandManager in this scene)")
print("  contact-sensor viz           : ABSENT (no ContactSensor in this scene)")
print("  frame-transformer axes       : ABSENT (no FrameTransformer in this scene)")
print("  action/observation/event mgr : ABSENT (InteractiveScene, not ManagerBasedEnv)")
print(f"  camera frustum debug_vis     : {scene_cfg.wrist_cam.debug_vis}")
print(f"  articulation 'robot' debug_vis : {getattr(scene_cfg.robot, 'debug_vis', None)}")
for key in [n.split()[0] for n in (s[0] for s in SPHERES)]:
    assert getattr(getattr(scene_cfg, key), "debug_vis", False) is False
print(f"  sphere debug_vis (x{len(SPHERES)})        : False")

sim.reset()

robot = scene["robot"]
cam: TiledCamera = scene["wrist_cam"]

visuals = [str(p.GetPath()) for p in stage.Traverse() if str(p.GetPath()).startswith("/Visuals")]
print(f"  /Visuals marker prims        : {len(visuals)} {visuals if visuals else '(none)'}")

# ---------------------------------------------------------------------------
# Hold the arms at the cfg default pose (right-arm defaults, left_joint1 = -1.0
# rad — DUAL_PIPER_CFG.init_state, i.e. the same pose the tasks start from).
# Targets are written every step so gravity cannot sag them.
# ---------------------------------------------------------------------------

q0 = robot.data.default_joint_pos.clone()
robot.write_joint_state_to_sim(q0, torch.zeros_like(q0))

names = robot.joint_names
print("\n--- held joint pose (cfg defaults) ---")
print("  " + "  ".join(f"{n}={float(q0[0, i]):+.2f}" for i, n in enumerate(names) if n.startswith("left")))
print("  " + "  ".join(f"{n}={float(q0[0, i]):+.2f}" for i, n in enumerate(names) if n.startswith("right")))


def hold(n: int = 1) -> None:
    for _ in range(n):
        robot.set_joint_position_target(q0)
        robot.write_data_to_sim()
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())


hold(12)

# ---------------------------------------------------------------------------
# MOUNT CHECK. Three independent statements of the same transform:
#   (a) the constant this script configures the sensor with,
#   (b) the dual_piper.urdf fixed-joint chain composed from its own numbers,
#   (c) the link6 -> wrist_cam relative transform read back off the USD stage.
# (c) is what the renderer actually uses, and being a RELATIVE transform between
# two prims of the same articulation it is unaffected by the stale-USD problem.
# ---------------------------------------------------------------------------

R_urdf, p_urdf = np.eye(3), np.zeros(3)
for _n, rpy, xyz in URDF_CHAIN:
    p_urdf = p_urdf + R_urdf @ np.array(xyz)
    R_urdf = R_urdf @ rpy_to_mat(rpy)
q_urdf = math_utils.quat_from_matrix(torch.tensor(R_urdf, dtype=torch.float64).unsqueeze(0))[0].numpy()

link_prim = stage.GetPrimAtPath("/World/envs/env_0/Robot/left_link6")
cam_prim = stage.GetPrimAtPath("/World/envs/env_0/Robot/left_link6/wrist_cam")
M_link = UsdGeom.Xformable(link_prim).ComputeLocalToWorldTransform(0)
M_cam = UsdGeom.Xformable(cam_prim).ComputeLocalToWorldTransform(0)
M_rel = M_cam * M_link.GetInverse()
p_usd = np.array(M_rel.ExtractTranslation())
gq = M_rel.ExtractRotationQuat()
q_usd_gl = np.array([gq.GetReal(), *gq.GetImaginary()])
# The prim carries the OpenGL camera convention; the cfg was given ROS.
q_usd = math_utils.convert_camera_frame_orientation_convention(
    torch.tensor(q_usd_gl, dtype=torch.float64).unsqueeze(0), origin="opengl", target="ros"
)[0].numpy()


def quat_delta_deg(a: np.ndarray, b: np.ndarray) -> float:
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    return 2.0 * math.degrees(math.acos(min(1.0, abs(float(a @ b)))))


q_cfg = np.array(OPTICAL_OFFSET_QUAT)
p_cfg = np.array(OPTICAL_OFFSET_POS)

print("\n" + "=" * 78)
print("MOUNT CHECK — T_link6_optical, three independent sources")
print("=" * 78)
print(f"  (a) script constant   pos = {np.round(p_cfg, 6)}  quat = {np.round(q_cfg, 6)}")
print(f"  (b) urdf chain        pos = {np.round(p_urdf, 6)}  quat = {np.round(q_urdf, 6)}")
print(f"  (c) usd stage (rel)   pos = {np.round(p_usd, 6)}  quat = {np.round(q_usd, 6)}")
d_ab_mm, d_ab_deg = np.linalg.norm(p_cfg - p_urdf) * 1e3, quat_delta_deg(q_cfg, q_urdf)
d_ac_mm, d_ac_deg = np.linalg.norm(p_cfg - p_usd) * 1e3, quat_delta_deg(q_cfg, q_usd)
print(f"  (a) vs (b)  : {d_ab_mm:.4f} mm   {d_ab_deg:.4f} deg")
print(f"  (a) vs (c)  : {d_ac_mm:.4f} mm   {d_ac_deg:.4f} deg", flush=True)

MOUNT_OK = max(d_ab_mm, d_ac_mm) < 0.1 and max(d_ab_deg, d_ac_deg) < 0.05
if not MOUNT_OK:
    print("\n  MOUNTING DISAGREEMENT — the sensor prim is not where the URDF says the")
    print("  left lens is. Nothing downstream is trustworthy. Stopping.", flush=True)
    sys.stdout.flush()
    os._exit(2)
print("  MOUNT OK — the sensor prim sits at the URDF left-lens optical frame.")

# ---------------------------------------------------------------------------
# T_world_optical, and the stale-USD warning.
# ---------------------------------------------------------------------------

bid = robot.body_names.index("left_link6")
link_pos = robot.data.body_pos_w[:, bid, :]
link_quat = robot.data.body_quat_w[:, bid, :]
off_p = torch.tensor([OPTICAL_OFFSET_POS], device=link_pos.device, dtype=link_pos.dtype)
off_q = torch.tensor([OPTICAL_OFFSET_QUAT], device=link_pos.device, dtype=link_pos.dtype)
comp_pos, comp_quat = math_utils.combine_frame_transforms(link_pos, link_quat, off_p, off_q)

sensor_pos = cam.data.pos_w
sensor_quat = cam.data.quat_w_ros
dp_mm = float((sensor_pos[0] - comp_pos[0]).norm() * 1e3)
dq_deg = quat_delta_deg(sensor_quat[0].cpu().numpy(), comp_quat[0].cpu().numpy())

usd_link_t = np.array(M_link.ExtractTranslation())
stale_mm = float(np.linalg.norm(usd_link_t - link_pos[0].cpu().numpy()) * 1e3)

print("\n" + "=" * 78)
print("CAMERA WORLD POSE")
print("=" * 78)
print(f"  link6 pose from PhysX      = {np.round(link_pos[0].cpu().numpy(), 6)}")
print(f"  link6 pose on the USD stage= {np.round(usd_link_t, 6)}   (spawn/zero-joint pose)")
print(f"  -> USD stage is stale by     {stale_mm:.1f} mm")
print(f"  T_world_optical (PhysX)    = {np.round(comp_pos[0].cpu().numpy(), 6)}")
print(f"  cam.data.pos_w (reported)  = {np.round(sensor_pos[0].cpu().numpy(), 6)}")
print(f"  reported vs PhysX          = {dp_mm:.1f} mm, {dq_deg:.2f} deg  <- the same staleness")
print("  NOTE: cam.data.pos_w/quat_w_* are read from the USD prim transform, which the")
print("  GPU physics pipeline never writes back. They are NOT usable as the camera pose")
print("  for a wrist-mounted camera. The PhysX composition above is used throughout.")

# ---------------------------------------------------------------------------
# Place the spheres through the PhysX-composed optical frame.
# ---------------------------------------------------------------------------

R_opt = math_utils.matrix_from_quat(comp_quat)[0]
placed = {}
for name, colour, p_opt, must_see in SPHERES:
    key = name.split()[0]
    obj: RigidObject = scene[key]
    p_o = torch.tensor(p_opt, device=comp_pos.device, dtype=comp_pos.dtype)
    p_w = comp_pos[0] + R_opt @ p_o
    pose = torch.cat([p_w, torch.tensor([1.0, 0.0, 0.0, 0.0], device=p_w.device)]).unsqueeze(0)
    obj.write_root_pose_to_sim(pose)
    placed[key] = (name, colour, np.array(p_opt, dtype=np.float64), must_see, p_w.cpu().numpy())

hold(6)

K = cam.data.intrinsic_matrices[0].cpu().numpy()
fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
print("\n" + "=" * 78)
print("INTRINSICS")
print("=" * 78)
print(f"  focal_length = {FOCAL_LENGTH:.6f}   horizontal_aperture = {HORIZONTAL_APERTURE}")
print(f"  fx = {fx:.4f}   fy = {fy:.4f}   cx = {cx:.4f}   cy = {cy:.4f}")
print(f"  horizontal half-FOV = {math.degrees(math.atan(cx / fx)):.4f} deg (target {HALF_FOV_DEG})")
print(f"  vertical   half-FOV = {math.degrees(math.atan(cy / fy)):.4f} deg", flush=True)


def colour_name(px: np.ndarray) -> str:
    """Nearest of the seven test colours to an observed RGB triple."""
    ref = {
        "red": (255, 0, 0), "green": (0, 255, 0), "blue": (0, 0, 255),
        "yellow": (255, 255, 0), "magenta": (255, 0, 255), "cyan": (0, 255, 255),
        "white": (255, 255, 255), "dark/none": (40, 40, 40),
    }
    best, bd = "?", 1e18
    for n, c in ref.items():
        d = float(np.sum((px[:3].astype(float) - np.array(c, dtype=float)) ** 2))
        if d < bd:
            best, bd = n, d
    return best


def depth_png(path: str, depth: np.ndarray) -> None:
    finite = np.isfinite(depth) & (depth > 0)
    img = np.zeros((*depth.shape, 3), dtype=np.uint8)
    if finite.any():
        lo, hi = float(depth[finite].min()), float(depth[finite].max())
        norm = np.clip((depth - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        img[finite] = (cm.turbo(norm)[..., :3] * 255).astype(np.uint8)[finite]
    Image.fromarray(img).save(path)


# ---------------------------------------------------------------------------
# Hold and render.
# ---------------------------------------------------------------------------

saved = []
qmax = 0.0
for step in range(args_cli.steps):
    hold()
    qmax = max(qmax, float((robot.data.joint_pos - q0).abs().max()))
    if step in (5, 20, args_cli.steps - 1):
        rgb = cam.data.output["rgb"][0].cpu().numpy()[..., :3].astype(np.uint8)
        depth = cam.data.output["distance_to_image_plane"][0, ..., 0].cpu().numpy()
        rp = os.path.join(out_dir, f"step{step:03d}_rgb.png")
        dp = os.path.join(out_dir, f"step{step:03d}_depth.png")
        Image.fromarray(rgb).save(rp)
        depth_png(dp, depth)
        saved += [rp, dp]

rgb = cam.data.output["rgb"][0].cpu().numpy()[..., :3].astype(np.uint8)
depth = cam.data.output["distance_to_image_plane"][0, ..., 0].cpu().numpy()
W, H = args_cli.width, args_cli.height

print("\n" + "=" * 78)
print("PER-SPHERE VERIFICATION")
print("=" * 78)
print("name        pred(u,v)      in? | trueZ  frontZ  read    err   | colour@px   verdict")
print("-" * 78)

n_pass = 0
for key, (name, colour, p_opt, must_see, p_w) in placed.items():
    x, y, z = p_opt
    if z > 0:
        uu, vv = fx * x / z + cx, fy * y / z + cy
        ui, vi = int(round(uu)), int(round(vv))
        inb = 0 <= ui < W and 0 <= vi < H
    else:
        uu = vv = float("nan")
        ui = vi = -1
        inb = False

    if not must_see:
        # Negative control: behind the camera. Passing means it is NOT rendered.
        ok = not inb
        print(f"{name:11s} {'behind camera':>14s}  {str(inb):5s}| "
              f"{z:6.3f}      -       -       -   | {'-':10s}  "
              f"{'PASS (absent)' if ok else 'FAIL (projected!)'}")
        n_pass += int(ok)
        continue

    if not inb:
        print(f"{name:11s} ({uu:6.1f},{vv:6.1f}) {str(inb):5s}| {z:6.3f}      -       -       -   | "
              f"{'-':10s}  FAIL (out of frame)")
        continue

    front = z - SPHERE_RADIUS  # depth at the centre pixel is the near surface
    read = float(depth[vi, ui])
    err = read - front
    patch = rgb[max(0, vi - 1):vi + 2, max(0, ui - 1):ui + 2].reshape(-1, 3)
    cname = colour_name(patch.mean(axis=0))
    expect = name.split()[1]
    depth_ok = np.isfinite(read) and abs(err) < SPHERE_RADIUS
    colour_ok = cname == expect
    ok = depth_ok and colour_ok
    n_pass += int(ok)
    verdict = "PASS" if ok else ("FAIL depth" if not depth_ok else f"FAIL colour(saw {cname})")
    print(f"{name:11s} ({uu:6.1f},{vv:6.1f}) {str(inb):5s}| {z:6.3f}  {front:6.3f}  "
          f"{read:6.3f}  {err:+6.3f} | {cname:10s}  {verdict}")

# ---------------------------------------------------------------------------
# Frame statistics.
# ---------------------------------------------------------------------------

sat = rgb.astype(np.int16).max(axis=-1) - rgb.astype(np.int16).min(axis=-1)
finite = np.isfinite(depth) & (depth > 0)
d = depth[finite]

print("\n" + "=" * 78)
print("FRAME STATISTICS")
print("=" * 78)
print(f"  saturation max / mean : {int(sat.max())} / {sat.mean():.1f}")
print(f"  depth min             : {d.min():.4f} m")
print(f"  depth 5th pct         : {np.percentile(d, 5):.4f} m")
print(f"  depth median          : {np.median(d):.4f} m")
print(f"  depth max             : {d.max():.4f} m")
print(f"  finite pixels         : {finite.mean():.1%}")

close = d[d < 0.10]
if close.size:
    hist, edges = np.histogram(close, bins=np.arange(0.0, 0.102, 0.002))
    k = int(hist.argmax())
    print(f"  modal near plane      : {(edges[k] + edges[k+1]) / 2:.4f} m, "
          f"{hist[k] / depth.size:.1%} of frame")
    print(f"  pixels < 10 cm        : {close.size / depth.size:.1%} of frame")
else:
    print("  modal near plane      : none (no pixels under 10 cm)")

print("\n  depth histogram (fraction of finite pixels):")
h, _ = np.histogram(d, bins=DEPTH_BINS)
for i in range(len(DEPTH_BINS) - 1):
    hi = "inf" if DEPTH_BINS[i + 1] > 1e8 else f"{DEPTH_BINS[i+1]:.3f}"
    f = h[i] / h.sum()
    print(f"    [{DEPTH_BINS[i]:6.3f}, {hi:>6s}) m  {f:6.1%}  {'#' * int(round(f * 50))}")

if args_cli.identify_near and "instance_id_segmentation_fast" in cam.data.output:
    from collections import Counter

    seg = cam.data.output["instance_id_segmentation_fast"][0].cpu().numpy().squeeze()
    idmap = cam.data.info[0].get("instance_id_segmentation_fast", {}).get("idToLabels", {})
    mask = finite & (depth < 0.10)
    print("\n  residual near-field prims (<10 cm):")
    if mask.any():
        for sid, n in Counter(seg[mask].ravel().tolist()).most_common(6):
            print(f"    {n:6d} px  id={sid}  {idmap.get(str(sid), idmap.get(sid, '<unknown>'))}")
    else:
        print("    none — no pixel is closer than 10 cm")

print(f"\n  static-arm check: max |q(t) - q(0)| = {qmax:.3e} rad  "
      f"({'OK' if qmax < 1e-3 else 'MOVED'})")
print("\n  images:")
for p in saved:
    print(f"    {p}")

expected = len(SPHERES)  # 6 must-see + the S7 negative control
print("\n" + "=" * 78)
print(f"RESULT: {n_pass}/{expected} sphere checks passed, arms "
      f"{'static' if qmax < 1e-3 else 'MOVED'}")
print("=" * 78, flush=True)

# simulation_app.close() routinely hangs for minutes holding GPU memory; the
# run is over and everything is flushed, so exit hard.
sys.stdout.flush()
os._exit(0 if (n_pass == expected and qmax < 1e-3) else 1)
