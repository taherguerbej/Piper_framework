"""LIVE Isaac Sim GUI scene for eyeballing the wrist camera. Nothing else.

This is a *look at it with your own eyes* diagnostic. There is no headless mode, no
annotator, no `data_types`, no image saved to disk, no policy, no RL, no training. A
plain USD ``Camera`` prim is parented to ``left_link6`` at the verified URDF-composed
optical offset, five coloured spheres are placed by computation in front of it, and a
second viewport window is bound to the camera so you can look through it.

    .venv/bin/python -u scripts/analysis/live_camera_view.py                   # --mount urdf
    .venv/bin/python -u scripts/analysis/live_camera_view.py --mount preflip

Close the Isaac Sim window (or Ctrl-C the terminal) to stop it.

Which way the lens points
-------------------------
``--mount`` selects the link6->optical transform; see ``MOUNTS`` below.

The default ``urdf`` is the real mount: what ``dual_piper.urdf`` composes to, which
since 2026-08-14 is also ``ZED_OPTICAL_OFFSET_POS/QUAT``. The lens looks along
``link6 +Z``, the gripper approach axis. Confirmed by eye that day — level horizon,
targets centred, the arm's own fingers at 38.7 deg right / 35.0 deg down, which is
where a wrist camera should see its gripper.

``preflip`` reproduces the bug this script found: before the fix,
``left_zed_mount_joint`` was a pure yaw ``rpy="0 0 0.7854"`` with no pitch, which aimed
the lens **90.00 deg away** from the approach axis — sideways past the gripper, which
ended up jammed against the right edge of frame at 48.9 deg. The printed MOUNT SANITY
block gives the angles for whichever is loaded.

The fix was a ``-1.5708`` pitch on ``left_zed_mount_joint`` (``dual_piper.urdf``,
``rpy="0 0 0.7854"`` -> ``rpy="0 -1.5708 0.7854"``), which makes the chain compose to
``pos (-0.08374, 0.001113, 0.035)``, ``quat (0.92388, 0, 0, -0.382683)`` — the training
constant, to 0.0026 mm and 0.00035 deg. That value was recorded as "the correct flip"
in ``HANDOFF_phase2_zed_renderer.md`` but had never been written to any URDF. Still
unverified against the physical rig: ``scripts/hw/collect_handeye.py`` measures
``T_link6_cam`` by eye-in-hand calibration and has never been run.

What this scene contains
------------------------
ground plane, dome light, ONE dual-Piper articulation, one camera prim, five spheres.
That is the whole scene — deliberately, because the heavier render scripts have been
running an 8 GB card out of VRAM.

Arms are STATIC. Joint positions are written once to ``DUAL_PIPER_CFG``'s defaults
(right-arm defaults, ``left_joint1 = -1.0`` rad) and the same targets are re-sent every
step so gravity cannot sag them.

The ZED housing visual
----------------------
``left_zed_camera_center`` (``dual_piper.urdf:299-314``) carries a 0.03 x 0.163 x 0.037
box at ``xyz 0 0 -0.016``, and the left-lens optical frame sits *inside* it on all three
axes — it filled 44.7% of the frame at a constant 0.0250 m in the 2026-08-13 render
check. A real ZED never sees its own housing, so this script makes it invisible.

What is changed, exactly: the ``visible`` attribute of the ``.../visuals`` Xform of the
``left_zed_camera_center`` link is set to ``invisible``, at runtime, before the timeline
plays. Nothing on disk changes and no other script is affected. ``.../collisions`` prims
are explicitly never touched — physics is bit-identical to training, and editing them
after the PhysX views exist would null ``Articulation._root_physx_view`` anyway. Pass
``--keep_housing`` to see the un-hidden version for comparison.

Seeing the camera on the robot
------------------------------
Because the URDF housing has to stay hidden to see anything, the script draws its own
ZED body marker on the wrist instead: same outer dimensions as the URDF box, but placed
the way real hardware sits, with the lens on the FRONT face rather than 25 mm inside.
It is a plain visual Cube parented to ``left_link6`` — no rigid-body props, no collision
props, no mass — so it rides the arm and affects nothing. ``--no_zed_body`` turns it off.
This is drawn at runtime; the robot asset on disk is not modified.

Two Isaac-side traps this works around (both found in earlier sessions)
-----------------------------------------------------------------------
1. The robot's meshes live inside INSTANCEABLE references, so ``stage.Traverse()`` never
   descends into them. Hiding is done on the ``.../visuals`` Xform, whose invisibility
   the instance proxies inherit.
2. The USD prim transform of a link inside a GPU-physics articulation is authored at the
   asset's ALL-ZERO joint pose and is never written back. It is stale by however far the
   arm has moved from zero. Sphere positions are therefore composed from the **PhysX**
   ``left_link6`` body state, not from the USD stage. Both poses are printed so the
   discrepancy is visible rather than silent. (The viewport render itself reads Fabric,
   which physics *does* update, so what you see through the camera is the live pose.)

Scope: this script reads ``DUAL_PIPER_CFG`` and ``dual_piper.urdf`` and changes neither.
It does not import, read or touch ``ZED_OPTICAL_OFFSET_POS/QUAT``, the pointing reward,
the visibility flag, the 51D observation, ``perception/geometry.py``, or any training
config. It is standalone.
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Live GUI wrist-camera view. No rendering to disk.")
parser.add_argument(
    "--keep_housing",
    action="store_true",
    help="Do NOT hide the ZED housing visual (shows the occlusion this script removes).",
)
parser.add_argument(
    "--mount",
    choices=["urdf", "preflip"],
    default="urdf",
    help="Which link6->optical transform to mount the camera with. See MOUNTS below.",
)
parser.add_argument(
    "--no_zed_body",
    action="store_true",
    help="Do not draw the ZED body marker on the wrist (it is drawn by default).",
)
parser.add_argument("--viewport_width", type=int, default=640, help="Width of the wrist-cam viewport window.")
parser.add_argument("--viewport_height", type=int, default=480, help="Height of the wrist-cam viewport window.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# This script is only meaningful with a window on screen. Force the GUI on and cameras
# enabled regardless of what was passed or what the defaults are.
args_cli.headless = False
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import math
import os
import sys
import traceback

import numpy as np
import torch

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.assets import AssetBaseCfg, RigidObject, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.utils import configclass
from pxr import UsdGeom

from isaac_so_arm101.robots.dual_piper import DUAL_PIPER_CFG

# ---------------------------------------------------------------------------
# Constants.
#
# Every value below is written out as a literal. This script imports nothing from
# the training package except the robot asset, so it can neither perturb nor be
# perturbed by ZED_OPTICAL_OFFSET_POS/QUAT or any env cfg.
# ---------------------------------------------------------------------------

ENV_NS = "/World/envs/env_0"
ROBOT_PATH = f"{ENV_NS}/Robot"
LINK6_PATH = f"{ROBOT_PATH}/left_link6"
CAMERA_PATH = f"{LINK6_PATH}/wrist_cam"
ZED_BODY_PATH = f"{LINK6_PATH}/zed_body_marker"
HOUSING_LINK = "left_zed_camera_center"

# Candidate T_link6_optical transforms. All quats are wxyz in the ROS optical
# convention (+Z forward out of the lens, +X image-right, +Y image-down).
#
#   urdf      what dual_piper.urdf's fixed-joint chain composes to. Since the
#             2026-08-14 mount fix this is ALSO ZED_OPTICAL_OFFSET_POS/QUAT — the
#             chain reproduces the training constant to 0.0026 mm / 0.00035 deg,
#             the residue being 0.7854-vs-pi/4 rounding. View direction is link6
#             +Z, the gripper approach axis. This is the real mount; use it.
#   preflip   what the chain composed to BEFORE that fix, when
#             `left_zed_mount_joint` was a pure yaw `rpy="0 0 0.7854"` with no
#             pitch: the trailing ROS body->optical joint maps the ZED body's +X
#             (not +Z) to the view direction, which forced the lens axis into
#             link6's XY plane — 90.00 deg off the approach axis, sideways past
#             the gripper. Kept only so the regression stays reproducible.
#
# The two share an identical image-right axis (0.7071, -0.7071, 0) and differ by
# exactly one 90 deg pitch about it. The old `analytic` and `hybrid` presets are
# gone: `analytic` is now the same transform as `urdf`, and `hybrid` was a
# stopgap pairing the pre-flip POSITION with the correct rotation, which no
# longer corresponds to anything.
MOUNTS = {
    "urdf": ((-0.08374, 0.001113, 0.035), (0.92388, 0.0, 0.0, -0.382683)),
    "preflip": ((-0.079498, 0.005355, 0.061), (0.653282, -0.653282, 0.270597, -0.270597)),
}
OPTICAL_OFFSET_POS, OPTICAL_OFFSET_QUAT = MOUNTS[args_cli.mount]

HALF_FOV_DEG = 55.0
HORIZONTAL_APERTURE = 20.955  # cm, the Isaac Lab / 35 mm-spherical default
SPHERE_RADIUS = 0.03

# (key, label, rgb, position in the OPTICAL frame: +Z forward, +X right, +Y down)
SPHERES = [
    ("S1", "red", (1.0, 0.0, 0.0), (0.00, 0.00, 0.30)),
    ("S2", "green", (0.0, 1.0, 0.0), (0.00, 0.00, 0.60)),
    ("S3", "blue", (0.0, 0.0, 1.0), (0.00, 0.00, 1.00)),
    ("S4", "yellow", (1.0, 1.0, 0.0), (0.30, 0.00, 0.60)),
    ("S5", "magenta", (1.0, 0.0, 1.0), (-0.30, 0.00, 0.60)),
]


def focal_length_for_half_fov(half_fov_deg: float, aperture: float) -> float:
    """Focal length (same units as ``aperture``) giving the requested horizontal half-FOV."""
    return (0.5 * aperture) / math.tan(math.radians(half_fov_deg))


FOCAL_LENGTH = focal_length_for_half_fov(HALF_FOV_DEG, HORIZONTAL_APERTURE)
# Squared pixels for a 4:3 window. Kit conforms the aperture to the window it is
# actually drawn in, so the horizontal half-FOV is the one that is nailed down.
VERTICAL_APERTURE = HORIZONTAL_APERTURE * 3.0 / 4.0


# ---------------------------------------------------------------------------
# Scene. Ground + dome light + one dual Piper + five visual-only spheres.
# The camera prim is spawned separately, below, so it gets a concrete prim path
# rather than going through the env-regex clone machinery.
# ---------------------------------------------------------------------------


@configclass
class LiveCamSceneCfg(InteractiveSceneCfg):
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


scene_cfg = LiveCamSceneCfg(num_envs=1, env_spacing=4.0)

# Test spheres: VISUAL ONLY. `collision_props` is omitted entirely so no CollisionAPI
# is ever applied; kinematic_enabled + disable_gravity mean they cannot fall or be
# pushed. They are spawned parked underground and repositioned by computation later.
for key, _label, colour, _p_opt in SPHERES:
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
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -50.0)),
        ),
    )


def hide_zed_housing(stage) -> None:
    """Make the ZED housing box invisible. Collisions are never touched."""
    print("\n--- ZED housing visual ---")
    hidden, collisions = [], []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if HOUSING_LINK not in path:
            continue
        if path.endswith("/collisions"):
            collisions.append(path)
        elif path.endswith("/visuals") and prim.IsA(UsdGeom.Imageable):
            if not args_cli.keep_housing:
                UsdGeom.Imageable(prim).MakeInvisible()
            hidden.append(path)
    if args_cli.keep_housing:
        print("  --keep_housing: the housing is left VISIBLE. It will fill ~45% of the view.")
    for path in hidden:
        print(f"  {'FOUND (still visible)' if args_cli.keep_housing else 'HIDDEN '}  {path}")
    for path in collisions:
        print(f"  KEPT (collision, untouched)  {path}")
    if not hidden:
        print(f"  <no '/visuals' Xform found under {HOUSING_LINK} — nothing was hidden>")
    print("    the 0.03 x 0.163 x 0.037 box at xyz 0 0 -0.016 (dual_piper.urdf:299-314);")
    print("    the left-lens frame sits inside it, so its far wall reads a constant 0.0250 m.")


def spawn_wrist_camera() -> tuple[np.ndarray, np.ndarray]:
    """Spawn the plain USD Camera prim under left_link6. Returns (pos, opengl quat)."""
    q_ros = torch.tensor([OPTICAL_OFFSET_QUAT], dtype=torch.float64)
    q_gl = math_utils.convert_camera_frame_orientation_convention(
        q_ros, origin="ros", target="opengl"
    )[0].numpy()

    cam_cfg = sim_utils.PinholeCameraCfg(
        focal_length=FOCAL_LENGTH,
        horizontal_aperture=HORIZONTAL_APERTURE,
        vertical_aperture=VERTICAL_APERTURE,
        clipping_range=(0.01, 20.0),
        lock_camera=True,
    )
    cam_cfg.func(
        CAMERA_PATH,
        cam_cfg,
        translation=OPTICAL_OFFSET_POS,
        orientation=tuple(float(v) for v in q_gl),
    )
    return np.array(OPTICAL_OFFSET_POS), q_gl


def spawn_zed_body_marker() -> None:
    """Draw a ZED-shaped body on the wrist so the camera is visible on the robot.

    This is a marker drawn BY THIS SCRIPT, not the URDF's housing — nothing on disk
    changes and the robot asset is untouched. It exists because the URDF's own housing
    box cannot be shown and looked through at the same time: it puts the lens frame
    *inside* itself, 25 mm behind its own front wall (see hide_zed_housing).

    Same outer dimensions as the URDF box (0.163 x 0.037 x 0.030 m along the optical
    X/Y/Z axes), placed the way a real ZED sits: lens on the FRONT face, body behind it.
    In optical coordinates that is a centre at (+0.060 right, +0.016 down, -0.015 back)
    from the left lens — the URDF box shifted 25 mm back along the view axis.

    It is a plain visual Cube: no rigid-body props, no collision props, no mass. It is
    parented to left_link6 so it rides the arm like real hardware would.
    """
    if args_cli.no_zed_body:
        print("\n--- ZED body marker ---")
        print("  --no_zed_body: not drawn.")
        return

    R = math_utils.matrix_from_quat(
        torch.tensor([OPTICAL_OFFSET_QUAT], dtype=torch.float64)
    )[0].numpy()
    centre_opt = np.array([0.060, 0.016, -0.015])
    centre_l6 = np.array(OPTICAL_OFFSET_POS) + R @ centre_opt

    body_cfg = sim_utils.CuboidCfg(
        size=(0.163, 0.037, 0.030),  # along optical X (baseline), Y (height), Z (depth)
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.14, 0.14, 0.16), metallic=0.4, roughness=0.35
        ),
    )
    body_cfg.func(
        ZED_BODY_PATH,
        body_cfg,
        translation=tuple(float(v) for v in centre_l6),
        orientation=OPTICAL_OFFSET_QUAT,
    )
    print("\n--- ZED body marker ---")
    print(f"  drawn at  {ZED_BODY_PATH}")
    print("  size      0.163 x 0.037 x 0.030 m  (optical X x Y x Z)")
    print(f"  centre    {np.round(centre_l6, 6)} in the left_link6 frame")
    print("            = optical (+0.060 right, +0.016 down, -0.015 back) from the lens")
    print("  visual only: no rigid-body props, no collision props, no mass. Parented to")
    print("  left_link6, so it rides the arm. This is a marker this script draws — the")
    print("  robot asset on disk is unchanged, and the URDF's own housing stays hidden.")


def report_debug_vis() -> None:
    print("\n--- debug visualizers (all off) ---")
    print("  command goal-pose marker     : ABSENT (no CommandManager in this scene)")
    print("  command current-pose marker  : ABSENT (no CommandManager in this scene)")
    print("  contact-sensor viz           : ABSENT (no ContactSensor in this scene)")
    print("  frame-transformer axes       : ABSENT (no FrameTransformer in this scene)")
    print("  action/observation/event mgr : ABSENT (InteractiveScene, not ManagerBasedRLEnv)")
    print("  camera frustum viz           : ABSENT (plain USD Camera prim, not a sensor)")
    print(f"  articulation 'robot' debug_vis : {getattr(scene_cfg.robot, 'debug_vis', None)}")
    for key, *_ in SPHERES:
        assert getattr(getattr(scene_cfg, key), "debug_vis", False) is False
    print(f"  sphere debug_vis (x{len(SPHERES)})           : False")


def open_wrist_viewport() -> bool:
    """Open a second viewport window bound to the camera prim. False if unavailable."""
    try:
        from omni.kit.viewport.utility import create_viewport_window
    except Exception as exc:  # extension not present in this build
        print(f"  omni.kit.viewport.utility unavailable ({exc.__class__.__name__}: {exc})")
        return False
    try:
        window = create_viewport_window(
            name="Wrist Camera",
            width=args_cli.viewport_width,
            height=args_cli.viewport_height,
            position_x=64,
            position_y=64,
        )
        if window is None:
            print("  create_viewport_window() returned None.")
            return False
        # Set it explicitly rather than relying on the camera_path kwarg, so a failure
        # here is attributable.
        window.viewport_api.camera_path = CAMERA_PATH
        print(f"  opened viewport window 'Wrist Camera' ({args_cli.viewport_width}"
              f"x{args_cli.viewport_height}) bound to {window.viewport_api.camera_path}")
        return True
    except Exception:
        traceback.print_exc()
        return False


def print_manual_viewport_steps(lead: str) -> None:
    print(f"\n  {lead}")
    print("    1. Window > Viewport > Viewport 2")
    print("    2. In the new viewport, click the camera dropdown (top-left, labelled")
    print("       'Perspective') > Cameras")
    print(f"    3. Pick the camera at:  {CAMERA_PATH}")
    print("       (in the Stage tree it is 'wrist_cam' under Robot > left_link6)")


def main() -> None:
    sim = SimulationContext(SimulationCfg(dt=1.0 / 60.0, device=args_cli.device))
    scene = InteractiveScene(scene_cfg)
    stage = sim.stage

    print("=" * 78)
    print("LIVE WRIST-CAMERA VIEW — GUI only, no annotators, no files written")
    print("=" * 78, flush=True)

    # Both of these must happen before sim.reset(): editing prims under the robot
    # after the PhysX views exist triggers a resync that nulls the articulation view.
    hide_zed_housing(stage)
    cam_off_pos, cam_off_quat_gl = spawn_wrist_camera()
    spawn_zed_body_marker()
    report_debug_vis()

    sim.reset()

    robot = scene["robot"]

    markers = [str(p.GetPath()) for p in stage.Traverse() if str(p.GetPath()).startswith("/Visuals")]
    print(f"  /Visuals marker prims        : {len(markers)} {markers if markers else '(none)'}")

    # -----------------------------------------------------------------------
    # Hold the arms at the cfg defaults: right-arm defaults, left_joint1 = -1.0 rad.
    # -----------------------------------------------------------------------
    q0 = robot.data.default_joint_pos.clone()
    robot.write_joint_state_to_sim(q0, torch.zeros_like(q0))

    def hold(n: int = 1) -> None:
        for _ in range(n):
            robot.set_joint_position_target(q0)
            robot.write_data_to_sim()
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim.get_physics_dt())

    hold(12)

    names = robot.joint_names
    print("\n--- held joint pose (DUAL_PIPER_CFG defaults, re-sent every step) ---")
    for side in ("left", "right"):
        print("  " + "  ".join(
            f"{n}={float(q0[0, i]):+.2f}" for i, n in enumerate(names) if n.startswith(side)
        ))

    # -----------------------------------------------------------------------
    # T_world_optical from PhysX (authoritative), and the stale USD pose for contrast.
    # -----------------------------------------------------------------------
    bid = robot.body_names.index("left_link6")
    link_pos = robot.data.body_pos_w[:, bid, :]
    link_quat = robot.data.body_quat_w[:, bid, :]
    off_p = torch.tensor([OPTICAL_OFFSET_POS], device=link_pos.device, dtype=link_pos.dtype)
    off_q = torch.tensor([OPTICAL_OFFSET_QUAT], device=link_pos.device, dtype=link_pos.dtype)
    cam_pos_w, cam_quat_w = math_utils.combine_frame_transforms(link_pos, link_quat, off_p, off_q)

    m_link = UsdGeom.Xformable(stage.GetPrimAtPath(LINK6_PATH)).ComputeLocalToWorldTransform(0)
    usd_link_t = np.array(m_link.ExtractTranslation())
    stale_mm = float(np.linalg.norm(usd_link_t - link_pos[0].cpu().numpy()) * 1e3)

    print("\n" + "=" * 78)
    print("CAMERA")
    print("=" * 78)
    print(f"  prim path            : {CAMERA_PATH}")
    print(f"  parent link          : {LINK6_PATH}")
    print(f"  mount preset         : --mount {args_cli.mount}")
    print(f"  offset pos (link6)   : {tuple(round(float(v), 6) for v in cam_off_pos)}")
    print(f"  offset quat wxyz ROS : {OPTICAL_OFFSET_QUAT}")
    print(f"  offset quat wxyz USD : {tuple(round(float(v), 6) for v in cam_off_quat_gl)}"
          "   (OpenGL convention, what the prim carries)")
    print(f"  focal length         : {FOCAL_LENGTH:.6f} cm")
    print(f"  horizontal aperture  : {HORIZONTAL_APERTURE:.6f} cm")
    print(f"  vertical aperture    : {VERTICAL_APERTURE:.6f} cm")
    h_half = math.degrees(math.atan(0.5 * HORIZONTAL_APERTURE / FOCAL_LENGTH))
    v_half = math.degrees(math.atan(0.5 * VERTICAL_APERTURE / FOCAL_LENGTH))
    print(f"  horizontal half-FOV  : {h_half:.4f} deg  (target {HALF_FOV_DEG})   full {2 * h_half:.4f} deg")
    print(f"  vertical   half-FOV  : {v_half:.4f} deg   full {2 * v_half:.4f} deg  (at 4:3)")
    print("  NOTE: Kit conforms the aperture to the viewport window's aspect ratio, so the")
    print("        vertical FOV on screen follows the window shape. Horizontal is the fixed one.")
    print("  clipping range       : (0.01, 20.0) m")

    # -----------------------------------------------------------------------
    # Where the lens actually points, relative to the arm's own hardware. A wrist
    # camera exists to watch what the gripper is about to touch, so the two numbers
    # that decide whether the mount is sane are the angle to the gripper approach
    # axis (link6 +Z) and where the gripper itself lands in frame.
    # -----------------------------------------------------------------------
    R_l6_opt = math_utils.matrix_from_quat(
        torch.tensor([OPTICAL_OFFSET_QUAT], dtype=torch.float64)
    )[0].numpy()
    approach = np.array([0.0, 0.0, 1.0])  # link6 +Z, the gripper approach axis
    tilt = math.degrees(math.acos(float(np.clip(R_l6_opt[:, 2] @ approach, -1.0, 1.0))))

    print("\n" + "=" * 78)
    print("MOUNT SANITY")
    print("=" * 78)
    print(f"  optical axes in the link6 frame, mount '{args_cli.mount}':")
    print(f"    +X image-right     = {np.round(R_l6_opt[:, 0], 4)}")
    print(f"    +Y image-down      = {np.round(R_l6_opt[:, 1], 4)}")
    print(f"    +Z view direction  = {np.round(R_l6_opt[:, 2], 4)}")
    print(f"  angle(view, gripper approach axis link6 +Z) = {tilt:.2f} deg")
    if tilt > 45.0:
        print("    ^^ the lens is aimed away from the gripper approach axis. A wrist camera")
        print("       normally looks ALONG it. Expected only under --mount preflip.")
    # Where the gripper hardware lands in frame (gripper_base is at the link6 origin,
    # the link7/link8 fingers 0.1358 m along link6 +Z; urdf:233-289).
    print("  the arm's own gripper, in this optical frame:")
    for label, p_l6 in (("gripper_base", (0.0, 0.0, 0.0)), ("link7/8 fingers", (0.0, 0.0, 0.1358))):
        d = np.array(p_l6) - np.array(OPTICAL_OFFSET_POS)
        x, y, z = d @ R_l6_opt[:, 0], d @ R_l6_opt[:, 1], d @ R_l6_opt[:, 2]
        if z <= 0:
            print(f"    {label:16s} BEHIND the lens (z = {z:+.4f} m) — not in frame")
            continue
        print(f"    {label:16s} {abs(math.degrees(math.atan2(x, z))):5.1f} deg "
              f"{'right' if x > 0 else 'left ':5s}  "
              f"{abs(math.degrees(math.atan2(y, z))):5.1f} deg "
              f"{'down' if y > 0 else 'up  '}   at {z * 100:5.1f} cm")
    print(f"  (frame edge is {HALF_FOV_DEG:.0f} deg from centre horizontally)")

    print("\n" + "=" * 78)
    print("CAMERA WORLD POSE")
    print("=" * 78)
    print(f"  left_link6 from PhysX      = {np.round(link_pos[0].cpu().numpy(), 6)}")
    print(f"  left_link6 quat  (wxyz)    = {np.round(link_quat[0].cpu().numpy(), 6)}")
    print(f"  camera pos (PhysX-composed)= {np.round(cam_pos_w[0].cpu().numpy(), 6)}")
    print(f"  camera quat wxyz ROS       = {np.round(cam_quat_w[0].cpu().numpy(), 6)}")

    # World-frame aim, so the tilted horizon on screen has a number attached to it.
    R_w = math_utils.matrix_from_quat(cam_quat_w)[0].cpu().numpy().astype(np.float64)
    right_w, down_w, fwd_w = R_w[:, 0], R_w[:, 1], R_w[:, 2]
    world_down = np.array([0.0, 0.0, -1.0])
    wd_img = world_down - float(world_down @ fwd_w) * fwd_w
    roll = math.degrees(math.atan2(float(wd_img @ right_w), float(wd_img @ down_w)))
    print(f"  view elevation             = {math.degrees(math.asin(float(fwd_w[2]))):+.1f} deg"
          "   (0 = horizontal, negative = looking down)")
    print(f"  view azimuth               = {math.degrees(math.atan2(float(fwd_w[1]), float(fwd_w[0]))):+.1f} deg"
          "   (from world +X)")
    print(f"  image roll                 = {roll:+.1f} deg"
          "   (0 = horizon level on screen)")
    print(f"  left_link6 on the USD stage= {np.round(usd_link_t, 6)}   (spawn/zero-joint pose)")
    print(f"  -> USD stage is stale by     {stale_mm:.1f} mm. The GPU physics pipeline never")
    print("     writes link transforms back to USD, so anything read through the USD API is")
    print("     the zero-joint pose. The spheres below use the PhysX composition; the viewport")
    print("     render reads Fabric, which IS updated, so the two agree on screen.")

    # -----------------------------------------------------------------------
    # Place the spheres by computing world positions through T_world_optical.
    # -----------------------------------------------------------------------
    R_opt = math_utils.matrix_from_quat(cam_quat_w)[0]
    print("\n" + "=" * 78)
    print("TEST SPHERES  (visual only: no collision API, kinematic, gravity off)")
    print("=" * 78)
    print(f"  radius {SPHERE_RADIUS} m. Optical frame is +Z forward, +X right, +Y down.")
    print("  world = T_world_link6 x T_link6_optical x p_optical")
    print("\n  name          optical (x, y, z)            world (x, y, z)")
    print("  " + "-" * 68)
    for key, label, _colour, p_opt in SPHERES:
        obj: RigidObject = scene[key]
        p_o = torch.tensor(p_opt, device=cam_pos_w.device, dtype=cam_pos_w.dtype)
        p_w = cam_pos_w[0] + R_opt @ p_o
        identity = torch.tensor([1.0, 0.0, 0.0, 0.0], device=p_w.device, dtype=p_w.dtype)
        obj.write_root_pose_to_sim(torch.cat([p_w, identity]).unsqueeze(0))
        w = p_w.cpu().numpy()
        print(f"  {key} {label:<9s} ({p_opt[0]:+.3f}, {p_opt[1]:+.3f}, {p_opt[2]:+.3f})"
              f"      ({w[0]:+.6f}, {w[1]:+.6f}, {w[2]:+.6f})")
    print("\n  S1/S2/S3 are all on the optical axis, so they project to the SAME pixel and the")
    print("  red one occludes the other two. That is sphere geometry, not a camera fault —")
    print("  expect red in the centre, yellow to its RIGHT, magenta to its LEFT.")

    hold(6)

    # -----------------------------------------------------------------------
    # Viewport. The main Perspective viewport is aimed at the robot first; that call
    # targets /OmniverseKit_Persp explicitly, so it cannot disturb the wrist viewport.
    # -----------------------------------------------------------------------
    sim.set_camera_view(eye=(1.4, 1.2, 1.0), target=(0.0, 0.15, 0.45))

    print("\n" + "=" * 78)
    print("VIEWPORT")
    print("=" * 78)
    if not open_wrist_viewport():
        print("  Could not open the second viewport programmatically.")
        print_manual_viewport_steps("Open it by hand instead:")
    else:
        print("  (It is a normal Kit window — drag/dock it wherever you like.)")
        print_manual_viewport_steps("If you close it, re-open it by hand:")

    print("\n" + "=" * 78)
    print("RUNNING — close the Isaac Sim window or Ctrl-C here to stop.")
    print("=" * 78, flush=True)

    while simulation_app.is_running():
        if sim.is_playing():
            robot.set_joint_position_target(q0)
            robot.write_data_to_sim()
            scene.write_data_to_sim()
            sim.step()
            scene.update(sim.get_physics_dt())
        else:
            sim.render()


try:
    main()
except KeyboardInterrupt:
    print("\ninterrupted")
except Exception:
    traceback.print_exc()
finally:
    # simulation_app.close() routinely hangs for minutes holding GPU memory; everything
    # is flushed by this point, so exit hard.
    sys.stdout.flush()
    os._exit(0)
