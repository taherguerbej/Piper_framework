#!/usr/bin/env python3
"""P3.5 -- the Isaac-rendered replication of the P3 smoke set. The one step owed before P4.

`HANDOFF_P3_visual_audit_2026-08-30.md` §11 defines this task and nothing more:

    Generate a ~500-frame replication of the P3 smoke set THROUGH THE ISAAC PATH -- same
    label generator, same 154x112 intrinsics, same regime mechanism, real scene (ground,
    lighting, the full robot), with the ZED-housing visibility decision RE-MADE EXPLICITLY
    for training rather than inherited from P2's measurement -- and re-run the same six
    pre-registered gates plus the estimator-matched cross-check against P2's numbers.

WHAT THIS CLOSES that the analytic run could not (contract §12):

  test 1  RGB is RGB and depth is `distance_to_image_plane`, not BGR and not ray length.
          Ray length is larger by 1/cos(bearing) -- +56 % at the 50 deg image corner -- so
          it is tested as a TREND against bearing, not as a single-point comparison.
  test 4  the label uses the RENDER-TIME pose: composed forward through the pose recomposed
          after the step that produced the frame, recovered backward from the pixels.
  test 5  no stale camera pose: `cam_pose_residual_mm` is a real measurement here, where in
          the analytic renderer it was a placeholder 0.0 and the P0.5 tripwire could not fire.

  ... plus the two things the audit measured as MISSING from the analytic set: the real
  depth-validity pattern, and how much of the frame the robot's own geometry occupies.

NOTHING ABOUT THE LABEL IS REDEFINED HERE. `perception.labels` is imported and called; the
sampling design is IMPORTED from `p3_generate_smoke_dataset` rather than copied, so the two
runs cannot drift. The gates are imported from the same place for the same reason.

THE HOUSING DECISION, MADE EXPLICITLY (audit §6)
------------------------------------------------
P2 hid `Robot/left_zed_camera_center/visuals` because it occludes 44.7 % of the frame -- correct
for a RESOLUTION MEASUREMENT, where a constant occluder only wastes sampling. That is a
measurement decision and this script refuses to inherit it silently: `--housing` is REQUIRED,
and both settings are measured (`--housing both` runs the census twice on the same poses).

Scope: reads DUAL_PIPER_CFG, the vision-env constants and the perception package; writes only
into `p3_results/isaac/`. Trains nothing, modifies no training constant, touches no checkpoint,
touches v5-R and v5-S not at all.

Run::

    # 1. cheap: scene, settling, pose recomposition and the placement plan. No rendering.
    env -u PYTHONPATH .venv/bin/python -u scripts/vision/p3_isaac_replication.py \
        --housing visible --probe

    # 2. the run
    env -u PYTHONPATH .venv/bin/python -u scripts/vision/p3_isaac_replication.py \
        --housing visible --frames 500 --headless
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--frames", type=int, default=500)
parser.add_argument("--frames-per-episode", type=int, default=10,
                    help="One SETTLED arm posture per episode, then this many target "
                         "placements from it. Settling is the expensive part and the P0.5 "
                         "lesson forbids shortening it, so the posture is held per episode "
                         "rather than random-walked per frame as the analytic run did.")
parser.add_argument("--seed", type=int, default=20260830,
                    help="Same default as the analytic run. The sampling helpers are imported "
                         "from it, so the same seed draws the same p_cam design.")
parser.add_argument("--out", type=Path, default=Path("p3_results/isaac"))
parser.add_argument("--housing", choices=["visible", "hidden", "both"], required=True,
                    help="REQUIRED, deliberately. 'visible' keeps the ZED housing the real "
                         "camera actually looks past; 'hidden' reproduces P2's measurement "
                         "convention; 'both' renders each frame twice and reports the census "
                         "for each, which is what the decision actually needs.")
parser.add_argument("--antialiasing", choices=["Off", "FXAA", "TAA", "DLSS", "DLAA"], default="Off",
                    help="MUST stay Off: IsaacLab's RenderCfg defaults to DLSS, which renders "
                         "internally at ~58%% of the requested size and neural-upscales, so the "
                         "sampling density would not be 154x112 at all.")
parser.add_argument("--settle-renders", type=int, default=3,
                    help="render()+update() passes before readback, so the RTX buffers settle. "
                         "Same value the P0.5 sweep uses.")
parser.add_argument("--probe", action="store_true",
                    help="Build the scene, settle one posture, recompose the frames and print "
                         "the placement plan, then exit. No rendering, no dataset.")
parser.add_argument("--dump-frames", type=int, default=12,
                    help="How many overlay PNGs to write for visual inspection.")
parser.add_argument("--max-roll-dev-deg", type=float, default=None, metavar="DEG",
                    help="OPT-IN POSTURE SCREEN. Reject any posture whose APPARENT HORIZON "
                         "ROLL deviates from the settled HOME posture's by more than DEG. "
                         "Roll is the angle of world-down projected into the image plane, "
                         "measured from image-down. Default None = OFF, which reproduces the "
                         "unconstrained runs exactly. THIS IS A CHOICE, NOT A FIX: the "
                         "unconstrained draw spans the full +-180 deg because the 0.9 envelope "
                         "really does roll the wrist that far, and the RIGHT band is whatever "
                         "v5-S actually commands at deployment -- which is unmeasured. This "
                         "flag makes the frames look like the live view; it does not make them "
                         "more correct. The achieved distribution is reported either way.")
parser.add_argument("--resolution", type=str, default=None, metavar="WxH",
                    help="SCREENING OVERRIDE. Spawn the camera, build the intrinsics and label "
                         "at this resolution instead of the pinned labels.IMAGE_WIDTH/HEIGHT. "
                         "The half-field is NOT overridden -- it stays labels.HALF_FOV_DEG, the "
                         "training constant -- so this moves fx exactly as adding pixels does. "
                         "Nothing in labels.py, dual_piper_vision_env_cfg.py or any test is "
                         "edited. Contract test 3's live-K abort stays armed: it is checked "
                         "against default_intrinsics(W, H) at the OVERRIDDEN size, so a "
                         "resolution that fails to reach the camera still aborts the run.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import isaaclab.utils.math as math_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import Camera, CameraCfg  # noqa: E402
from isaaclab.sim import RenderCfg, SimulationCfg, SimulationContext  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from pxr import UsdGeom  # noqa: E402

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO / "scripts" / "vision"))

from isaac_so_arm101.bridge import action_space  # noqa: E402
from isaac_so_arm101.perception import (  # noqa: E402
    baseline_estimate,
    depth_reduce,
    fk,
    geometry,
    labels,
    synthetic,
)
from isaac_so_arm101.robots.dual_piper import DUAL_PIPER_CFG  # noqa: E402
from isaac_so_arm101.training.dual_piper_vision_env_cfg import (  # noqa: E402
    CAMERA_HORIZONTAL_APERTURE,
    TARGET_MARKER_COLOR,
    TARGET_MARKER_RADIUS,
    URDF_OPTICAL_OFFSET_POS,
    URDF_OPTICAL_OFFSET_QUAT,
    _focal_length_for_half_fov,
)

# The sampling design, the regime mix, the P2 reference and the gates are IMPORTED, never
# copied: one definition site, so the analytic and rendered runs cannot silently diverge.
import p3_generate_smoke_dataset as p3gen  # noqa: E402

ENV_NS = "/World/envs/env_0"
ROBOT_PATH = f"{ENV_NS}/Robot"
LINK6_PATH = f"{ROBOT_PATH}/left_link6"
HOUSING_PRIM = f"{ROBOT_PATH}/left_zed_camera_center/visuals"
W, H = labels.IMAGE_WIDTH, labels.IMAGE_HEIGHT
if args_cli.resolution:
    W, H = (int(v) for v in args_cli.resolution.strip().lower().split("x"))
# `p3gen` OWNS the target-placement design and this script calls into it
# (`_p_cam_in_frustum`, `_p_cam_out_of_frustum`). Its frustum sampling reads its own module
# resolution for the VERTICAL extent (`tan_v = 0.5*IMG_H/fy`), so if only this module's W,H
# moved, the plan would be drawn for a 112-row camera and rendered by a 126-row one -- the
# labels would be wrong rather than absent. Push the override into the module that owns it.
p3gen.IMG_W, p3gen.IMG_H = W, H

# The prim name carries the resolution, so two runs at different sizes cannot be confused in
# a USD stage or a log. It used to be hardcoded `p3_cam_154x112`.
CAM_PATH = f"{LINK6_PATH}/p3_cam_{W}x{H}"

HALF_FOV_DEG = labels.HALF_FOV_DEG
FOCAL_LENGTH = _focal_length_for_half_fov(HALF_FOV_DEG, CAMERA_HORIZONTAL_APERTURE)
RADIUS = TARGET_MARKER_RADIUS
DEPTH_ANNOTATOR = "distance_to_image_plane"     # NOT distance_to_camera -- see module docstring
CLIP_RANGE = (0.01, 20.0)

#: The occluder's radius is FIXED here, where the analytic run drew it from [0.03, 0.06]:
#: a spawned USD sphere's radius cannot vary per frame without rescaling the prim. The
#: apparent size is still varied, by the distance along the ray that the analytic planner
#: already sampled (`z_occ = z_target * U(0.45, 0.80)`), so the coverage range is preserved.
OCC_RADIUS = 0.045
OCC_COLOR = (0.10, 0.55, 0.20)

#: Self-geometry census: finite-depth pixels nearer than this are near-field structure
#: rigidly attached to the wrist (housing / mount / gripper), not scene background. The
#: audit measured P2's wedge as the NEAREST thing in frame while the target sat at 0.3-0.75 m.
NEAR_FIELD_M = 0.15

SETTLE_STEPS = 180          # 3.0 s at dt = 1/60, >= 5 tau (tau = k_d/k_p <= 0.583 s here)
SETTLE_TAIL_STEPS = 50
SETTLE_TOL_MM = 0.02
CAM_POSE_RESIDUAL_BOUND_MM = 1.0   # contract §7.2, PROVISIONAL. P2's fixed pipeline: 0.1803 mm

AA_SETTING = "/rtx/post/aa/op"
AA_MAP = {"off": 0, "taa": 1, "fxaa": 2, "dlss": 3, "dlaa": 4}


def _force_antialiasing(mode: str) -> int:
    """Set AA and VERIFY it took -- SimulationContext swallows the failure in a bare except,
    which would leave DLSS silently upscaling and the frames would not be 154x112 at all."""
    import carb
    import omni.replicator.core as rep

    rep.settings.set_render_rtx_realtime(antialiasing=mode)
    got = carb.settings.get_settings().get(AA_SETTING)
    want = AA_MAP[mode.lower()]
    if got != want:
        raise SystemExit(f"ABORT: antialiasing did not take ({AA_SETTING} = {got!r}, want {want}).")
    return got


@configclass
class SceneCfg(InteractiveSceneCfg):
    """The REAL scene, deliberately: ground plane, dome light, the whole dual-Piper robot.
    That is the difference from the analytic run, whose background was one flat grey value."""

    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0),
    )
    robot = DUAL_PIPER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    target = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/P3Target",
        spawn=sim_utils.SphereCfg(
            radius=RADIUS,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=TARGET_MARKER_COLOR, metallic=0.0, roughness=0.9),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=1e-4),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -50.0)),
    )
    occluder = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/P3Occluder",
        spawn=sim_utils.SphereCfg(
            radius=OCC_RADIUS,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=OCC_COLOR, metallic=0.0, roughness=0.9),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=1e-4),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -50.0)),
    )


def set_housing_visible(stage, visible: bool, quiet: bool = False) -> bool:
    """Show or hide the ZED housing visual. Returns whether the prim was found."""
    prim = stage.GetPrimAtPath(HOUSING_PRIM)
    if not prim.IsValid():
        if not quiet:
            print(f"  WARNING: {HOUSING_PRIM} not found -- housing flag has no effect")
        return False
    img = UsdGeom.Imageable(prim)
    img.MakeVisible() if visible else img.MakeInvisible()
    if not quiet:
        print(f"  ZED housing visual: "
              f"{'VISIBLE (the real camera view)' if visible else 'HIDDEN (P2 convention)'}")
    return True


def spawn_camera() -> Camera:
    """One camera at 154x112, at the NOMINAL link6 offset. `focal_length` is SOLVED from the
    half-FOV and the aperture, never hand-set, so `fx` follows the resolution automatically."""
    q_ros = torch.tensor([tuple(float(v) for v in URDF_OPTICAL_OFFSET_QUAT)], dtype=torch.float64)
    q_gl = math_utils.convert_camera_frame_orientation_convention(
        q_ros, origin="ros", target="opengl")[0]
    spawn_cfg = sim_utils.PinholeCameraCfg(
        focal_length=FOCAL_LENGTH,
        horizontal_aperture=CAMERA_HORIZONTAL_APERTURE,
        vertical_aperture=CAMERA_HORIZONTAL_APERTURE * H / W,
        clipping_range=CLIP_RANGE,
    )
    spawn_cfg.func(CAM_PATH, spawn_cfg,
                   translation=tuple(float(v) for v in URDF_OPTICAL_OFFSET_POS),
                   orientation=tuple(float(v) for v in q_gl))
    return Camera(cfg=CameraCfg(
        prim_path=CAM_PATH, update_period=0.0, width=W, height=H,
        data_types=["rgb", DEPTH_ANNOTATOR],
        update_latest_camera_pose=True, spawn=None,
        offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="ros"),
    ))


def _horizon_roll_deg(T_world_optical: np.ndarray) -> float:
    """Apparent horizon roll: world-DOWN projected into the image plane, measured from
    image-down (+Y) toward image-right (+X). 0 deg = floor at the bottom of the frame,
    +-90 deg = the scene appears rotated a quarter turn.

    ROS optical convention (+X right, +Y down, +Z forward), so the rotation's TRANSPOSE maps
    world -> optical. This is a property of the CAMERA POSE only; it says nothing about the
    label, and no label or intrinsic depends on it.
    """
    R = np.asarray(T_world_optical, dtype=np.float64)[:3, :3]
    d = R.T @ np.array([0.0, 0.0, -1.0])
    return float(np.degrees(np.arctan2(d[0], d[1])))


def _roll_dev_deg(roll: float, ref: float) -> float:
    """Smallest absolute angular deviation between two rolls, wrapped to [0, 180]."""
    return abs((roll - ref + 180.0) % 360.0 - 180.0)


def _plan_occluder(rng, p_cam: np.ndarray, want_partial: bool, K):
    """`p3gen._occluder_for`'s algorithm, with the occluder RADIUS FIXED at `OCC_RADIUS`.

    DEVIATION, forced by the renderer and stated at its site: `p3gen._occluder_for` draws
    `r_occ ~ U(0.03, 0.06)` per frame, which a spawned USD sphere cannot do -- its radius is
    baked at spawn. Planning with a radius the renderer will not use would put most PARTIAL
    draws outside the tau band once rendered. The apparent size is still varied, by the
    distance along the ray (`z_occ = z_target * U(0.45, 0.80)`), which is the same knob
    p3gen uses. Everything else -- the offset search, the acceptance band, and the fact that
    acceptance is judged on a RENDER rather than on analytic overlap -- is unchanged.

    This is only the PLAN. The `visible_fraction` that reaches the label is measured from the
    Isaac two-render ratio, never from this.
    """
    z_occ = float(p_cam[2]) * float(rng.uniform(0.45, 0.80))
    centre_on_ray = p_cam * (z_occ / float(p_cam[2]))
    for _ in range(40):
        off = (rng.uniform(-1.6, 1.6) if want_partial else rng.uniform(-0.25, 0.25)) * OCC_RADIUS
        axis = np.array([1.0, 0.0, 0.0]) if rng.random() < 0.5 else np.array([0.0, 1.0, 0.0])
        occ = synthetic.Sphere(centre_on_ray + axis * off, OCC_RADIUS, color=OCC_COLOR)
        vf = synthetic.render_sphere_view(
            synthetic.Sphere(p_cam, RADIUS), K, occluders=(occ,)).visible_fraction
        if want_partial and labels.TAU_LO <= vf <= labels.TAU_HI:
            return occ
        if not want_partial and vf < labels.TAU_LO:
            return occ
    return None


def _red_mask(rgb: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """The permissive target mask, from the SAME detector the round trip uses."""
    det = baseline_estimate.detect_red_blob(rgb, depth, strict=False)
    return det.mask if det is not None else np.zeros(depth.shape, dtype=bool)


def _green_mask(rgb: np.ndarray) -> np.ndarray:
    g = rgb[..., 1].astype(np.int16)
    r = rgb[..., 0].astype(np.int16)
    b = rgb[..., 2].astype(np.int16)
    return (g > np.maximum(r, b) + 10) & (g > 40)


def _census(rgb, depth, tgt_mask, occ_mask) -> dict:
    """What is actually in this frame -- the measurement the analytic set could not make.

    `structure` is every finite-depth pixel that is neither target nor occluder: the robot,
    its housing and mount, and the ground plane. Split at NEAR_FIELD_M because self-geometry
    rigidly attached to the wrist is the part a network trained without it would meet as a
    permanent novel occluder at deployment.
    """
    finite = np.isfinite(depth) & (depth > 0)
    other = finite & ~tgt_mask & ~occ_mask
    near = other & (depth < NEAR_FIELD_M)
    n = depth.size
    return {
        "frac_finite_depth": float(finite.mean()),
        "frac_target_px": float(tgt_mask.mean()),
        "frac_occluder_px": float(occ_mask.mean()),
        "frac_structure_px": float(other.mean()),
        "frac_near_field_px": float(near.mean()),
        "n_structure_px": int(other.sum()),
        "n_near_field_px": int(near.sum()),
        "min_structure_depth_m": float(depth[other].min()) if other.any() else float("nan"),
    }


def _cross(img, uv, k, colour, arm=8):
    if uv is None or not np.all(np.isfinite(uv)):
        return
    hh, ww = img.shape[:2]
    cu, cv = int(round(uv[0] * k)), int(round(uv[1] * k))
    for d in range(-arm, arm + 1):
        if 0 <= cv < hh and 0 <= cu + d < ww:
            img[cv, cu + d] = colour
        if 0 <= cv + d < hh and 0 <= cu < ww:
            img[cv + d, cu] = colour


def main() -> int:
    t_start = time.perf_counter()
    sim = SimulationContext(SimulationCfg(
        dt=1.0 / 60.0, device=args_cli.device,
        render=RenderCfg(antialiasing_mode=args_cli.antialiasing)))
    aa_op = _force_antialiasing(args_cli.antialiasing)
    scene = InteractiveScene(SceneCfg(num_envs=1, env_spacing=4.0))
    stage = sim.stage

    print("=" * 100)
    print("P3.5 -- ISAAC REPLICATION OF THE P3 SMOKE SET")
    print("=" * 100)
    print(f"  antialiasing '{args_cli.antialiasing}' verified ({AA_SETTING} = {aa_op})")
    housing_modes = ["visible", "hidden"] if args_cli.housing == "both" else [args_cli.housing]
    set_housing_visible(stage, housing_modes[0] == "visible")
    cam = spawn_camera()
    sim.reset()

    robot, target, occluder = scene["robot"], scene["target"], scene["occluder"]
    bid = robot.body_names.index("left_link6")
    dev, dtp = robot.data.joint_pos.device, robot.data.joint_pos.dtype
    off_p = torch.tensor([URDF_OPTICAL_OFFSET_POS], device=dev, dtype=dtp)
    off_q = torch.tensor([URDF_OPTICAL_OFFSET_QUAT], device=dev, dtype=dtp)

    left_ids = [robot.joint_names.index(f"left_joint{i}") for i in range(1, 7)]
    env = action_space.training_envelope(arm="left")
    print(f"  left 0.9 envelope from {env.source}, factor {env.factor}")
    print(f"  camera 154x112, focal {FOCAL_LENGTH:.4f} cm, aperture {CAMERA_HORIZONTAL_APERTURE}")

    def _frames_now():
        """(CAM_P, R_OPT) composed from PhysX at the CURRENT state.

        Never `Camera.data.pos_w` and never the camera prim's USD transform: both were
        measured stale at the link6 rest pose (344.6 mm / 78.4 deg) on 2026-08-14. This is
        the P0.5 authority rule, and it is the whole reason contract test 4 exists.
        """
        lp = robot.data.body_pos_w[:, bid, :]
        lq = robot.data.body_quat_w[:, bid, :]
        cp, cq = math_utils.combine_frame_transforms(lp, lq, off_p, off_q)
        return (cp[0].double().cpu().numpy(),
                math_utils.matrix_from_quat(cq)[0].double().cpu().numpy())

    def _T_now():
        p, R = _frames_now()
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, p
        return T

    def _stale_sources_delta(cam_p: np.ndarray) -> tuple[float, float]:
        """How far the two forbidden pose sources are from the composed one, in mm.

        Reported, never asserted: `update_latest_camera_pose=True` is set on the CameraCfg,
        so `cam.data.pos_w` MAY be fresh here. That is worth knowing either way -- what the
        label path must never do is DEPEND on it, which is structural and is asserted by the
        offline test, not by this number.
        """
        try:
            d_cam = 1000.0 * float(np.linalg.norm(
                cam.data.pos_w[0].double().cpu().numpy() - cam_p))
        except Exception:
            d_cam = float("nan")
        try:
            m = UsdGeom.Xformable(stage.GetPrimAtPath(CAM_PATH)).ComputeLocalToWorldTransform(0)
            usd_p = np.array([m[3][0], m[3][1], m[3][2]], dtype=np.float64)
            d_usd = 1000.0 * float(np.linalg.norm(usd_p - cam_p))
        except Exception:
            d_usd = float("nan")
        return d_cam, d_usd

    def _phys_step(q_hold):
        robot.set_joint_position_target(q_hold)
        robot.write_data_to_sim()
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())

    def _settle(q_full) -> tuple[float, float]:
        """Teleport to `q_full` and settle >= 5 tau, gating on FINITE-DIFFERENCED optical-origin
        motion -- never `data.joint_vel`, which is frozen non-zero at rest on this stack and
        can therefore never converge. Returns (tail mm/step, step12 -> converged mm)."""
        robot.write_joint_state_to_sim(q_full, torch.zeros_like(q_full))
        for _ in range(12):
            _phys_step(q_full)
        p12 = _frames_now()[0]
        prev, step_mm = p12, []
        for _ in range(SETTLE_STEPS - 12):
            _phys_step(q_full)
            now = _frames_now()[0]
            step_mm.append(1000.0 * float(np.linalg.norm(now - prev)))
            prev = now
        return max(step_mm[-SETTLE_TAIL_STEPS:]), 1000.0 * float(np.linalg.norm(prev - p12))

    def _park(asset):
        st = asset.data.default_root_state.clone()
        st[:, 0:3] = torch.tensor([0.0, 0.0, -50.0], device=st.device, dtype=st.dtype)
        st[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=st.device, dtype=st.dtype)
        st[:, 7:] = 0.0
        asset.write_root_state_to_sim(st)

    def _place(asset, p_w):
        st = asset.data.default_root_state.clone()
        st[:, 0:3] = torch.tensor(np.asarray(p_w, dtype=np.float64),
                                  device=st.device, dtype=st.dtype)
        st[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=st.device, dtype=st.dtype)
        st[:, 7:] = 0.0
        asset.write_root_state_to_sim(st)

    def _grab(q_pin):
        """One physics step + settle renders, then read RGB, depth and the LIVE intrinsics.

        `q_pin` MUST be the SETTLED joint positions (`robot.data.joint_pos` after the settle
        loop), never the commanded `q_des`. The arm rests at its PD equilibrium, which is
        NOT where it was commanded -- it has sagged under gravity. Re-writing the command
        each frame teleports it back to the un-sagged pose and the camera jumps:
        MEASURED 2026-08-30, `cam_pose_residual_mm` = 41.289 mm on episode 1 against a
        1.0 mm bound, caught by the G6 tripwire on its first run. This mirrors
        `p05_resolution_sweep.py:646` (`Q_PIN = robot.data.joint_pos.clone()`), which is the
        line that fix came from.
        """
        robot.write_joint_state_to_sim(q_pin, torch.zeros_like(q_pin))
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())
        for _ in range(args_cli.settle_renders):
            sim.render()
            cam.update(sim.get_physics_dt(), force_recompute=True)
        sim.render()
        cam.update(sim.get_physics_dt(), force_recompute=True)
        rgb = cam.data.output["rgb"][0, ..., :3].detach().cpu().numpy().astype(np.uint8)
        depth = np.squeeze(
            cam.data.output[DEPTH_ANNOTATOR][0].detach().cpu().numpy()).astype(np.float32)
        K = cam.data.intrinsic_matrices[0].double().cpu().numpy()
        return rgb, depth, K

    # ---------------------------------------------------------------- intrinsics check
    q_home = robot.data.default_joint_pos.clone()
    tail, d12 = _settle(q_home)
    print(f"\n  HOME SETTLE  tail {tail:.5f} mm/step (tol {SETTLE_TOL_MM})   "
          f"step12->converged {d12:.3f} mm")
    if tail > SETTLE_TOL_MM:
        raise SystemExit(f"ABORT: arm still moving at {tail:.5f} mm/step -- the P0.5 defect.")

    q_pin_home = robot.data.joint_pos.clone()      # the SETTLED state, not q_home
    _, _, K_live = _grab(q_pin_home)
    K_expect = labels.default_intrinsics(W, H)
    dK = float(np.abs(K_live - K_expect).max())
    print(f"  RESOLUTION {W}x{H}  half-FOV {HALF_FOV_DEG:.1f} deg"
          + ("" if args_cli.resolution is None else
             f"   <- OVERRIDE, pinned is {labels.IMAGE_WIDTH}x{labels.IMAGE_HEIGHT}"))
    print(f"  LIVE INTRINSICS (contract test 3, against the camera not the config)")
    print(f"    fx {K_live[0,0]:.4f} (expect {K_expect[0,0]:.4f})   "
          f"cx,cy {K_live[0,2]:.2f},{K_live[1,2]:.2f}   max|dK| {dK:.5f}")
    if dK > 0.05:
        raise SystemExit(f"ABORT: live K disagrees with labels.default_intrinsics() by {dK:.4f}. "
                         f"The resolution did not propagate to the intrinsics.")
    K = K_live
    ROLL_REF = _horizon_roll_deg(_T_now())
    print(f"  HORIZON ROLL of the settled HOME posture: {ROLL_REF:+.1f} deg"
          + ("   (posture screen OFF -- full +-180 deg draw)" if args_cli.max_roll_dev_deg is None
             else f"   <- postures screened to within +-{args_cli.max_roll_dev_deg:.0f} deg of it"))

    # ---------------------------------------------------------------- the plan
    rng = np.random.default_rng(args_cli.seed)
    n_ep = max(1, args_cli.frames // args_cli.frames_per_episode)
    total = n_ep * args_cli.frames_per_episode
    exact = {k: p3gen.MIX[k] * total for k in p3gen.MIX}
    alloc = {k: int(math.floor(v)) for k, v in exact.items()}
    for k in sorted(p3gen.MIX, key=lambda k: exact[k] - alloc[k], reverse=True):
        if sum(alloc.values()) >= total:
            break
        alloc[k] += 1
    schedule = [k for k, n_k in alloc.items() for _ in range(n_k)]
    rng.shuffle(schedule)
    print(f"\n  PLAN  {n_ep} episodes x {args_cli.frames_per_episode} frames = {total}")
    print(f"        wanted mix {alloc}  (imported from p3_generate_smoke_dataset.MIX)")

    if args_cli.probe:
        q_full = q_home.clone()
        a = rng.random(6) * 2.0 - 1.0
        q_full[0, left_ids] = torch.tensor(env.to_q_des(a), device=dev, dtype=dtp)
        tail, d12 = _settle(q_full)
        T = _T_now()
        d_cam, d_usd = _stale_sources_delta(T[:3, 3])
        print(f"\n  PROBE -- one random posture from the 0.9 envelope")
        print(f"    q      {np.round(env.to_q_des(a), 4)}")
        print(f"    settle tail {tail:.5f} mm/step   step12->conv {d12:.3f} mm")
        print(f"    optical origin (world)  {np.round(T[:3, 3], 6)}")
        print(f"    |composed - cam.data.pos_w|          {d_cam:8.3f} mm")
        print(f"    |composed - camera prim USD xform|   {d_usd:8.3f} mm")
        for i in range(4):
            p_cam = p3gen._p_cam_in_frustum(rng, K)
            p_w = geometry.transform_point(T, p_cam)
            print(f"    plan {i}: p_cam {np.round(p_cam, 4)} -> world {np.round(p_w, 4)}"
                  f"   ground clearance {p_w[2]-RADIUS:+.3f} m")
        print("\n  probe complete, no frames rendered.")
        return 0

    # ---------------------------------------------------------------- the run
    out = Path(args_cli.out)
    out.mkdir(parents=True, exist_ok=True)
    frames, rows = [], []
    census_by_mode = {m: [] for m in housing_modes}
    worst_residual_mm, skipped = 0.0, 0
    ray_len_probe = []          # (bearing_deg, z_meas/z_analytic) -- contract test 1
    stale_deltas = []

    posture_tries, posture_yield = [], []
    roll_rejects = 0
    for ep in range(n_ep):
        # One settled posture per episode -- SCREENED on two things, not one.
        #
        # The probe found the second screen the hard way: the wrist camera sits at world
        # z ~ 0.19 m, so a posture that points it downward puts every 0.30-0.75 m placement
        # BELOW THE GROUND PLANE -- 3 of 4 planned targets on the first random draw. Those
        # frames are individually rejected by the per-frame loop, but a floor-pointing
        # posture loses the WHOLE episode, so it is cheaper and more honest to reject the
        # posture up front and report how often that happens.
        #
        # DEVIATION, stated: this makes the posture distribution not-uniform over the 0.9
        # envelope. It does not touch the label, the intrinsics or the sampling of p_cam --
        # only which camera poses get used. The posture distribution was ALREADY flagged as
        # unrepresentative (audit axis C, OPEN); the acceptance rate is reported so the size
        # of this extra restriction is visible rather than hidden.
        got_posture = False
        # With the roll screen on, most attempts are rejected by FK before any physics runs,
        # so the budget can be far larger without costing time. Off, it stays exactly 40.
        _budget = 40 if args_cli.max_roll_dev_deg is None else 600
        for _attempt in range(_budget):
            a = rng.random(6) * 2.0 - 1.0
            q_des = env.to_q_des(a)
            if args_cli.max_roll_dev_deg is not None:
                # CHEAP PRE-SCREEN, before any physics: roll is a function of the joint angles
                # alone. The settled pose sags a little under gravity, so this is a screen on
                # the COMMANDED posture; the roll REPORTED per frame is always the settled
                # T_render one, and the achieved distribution is printed so the gap is visible.
                roll_cmd = _horizon_roll_deg(
                    fk.left_base_to_link6(np.asarray(q_des, dtype=np.float64))
                    @ geometry.T_link6_optical())
                if _roll_dev_deg(roll_cmd, ROLL_REF) > args_cli.max_roll_dev_deg:
                    roll_rejects += 1
                    continue
            q_full = q_home.clone()
            q_full[0, left_ids] = torch.tensor(q_des, device=dev, dtype=dtp)
            tail, _ = _settle(q_full)
            if tail > SETTLE_TOL_MM:
                continue
            T_try = _T_now()
            body_try = robot.data.body_pos_w[0].double().cpu().numpy()
            probe_rng = np.random.default_rng(args_cli.seed + 977 * ep)
            n_ok = 0
            for _ in range(20):
                pw = geometry.transform_point(T_try, p3gen._p_cam_in_frustum(probe_rng, K))
                if pw[2] - RADIUS > 0.0 and float(
                        np.min(np.linalg.norm(body_try - pw[None, :], axis=1))) - RADIUS >= 0.02:
                    n_ok += 1
            posture_yield.append(n_ok / 20.0)
            if n_ok >= 8:
                got_posture = True
                break
        posture_tries.append(_attempt + 1)
        if not got_posture:
            raise SystemExit(
                f"ABORT: {_budget} postures in a row either failed the settle/roll gate or "
                "could not place "
                "a target above ground. That is a scene/envelope problem, not a sampling one.")
        T_plan = _T_now()
        CAM_P_PLAN = T_plan[:3, 3].copy()
        # The settled equilibrium, re-applied every frame so the arm cannot drift across the
        # episode. NOT `q_full`: see `_grab`.
        Q_PIN = robot.data.joint_pos.clone()
        body_p = robot.data.body_pos_w[0].double().cpu().numpy()

        order = schedule[ep * args_cli.frames_per_episode:(ep + 1) * args_cli.frames_per_episode]
        for step, want in enumerate(order):
            plan = None
            for _try in range(60):
                if want == "HIDDEN" and rng.random() < 0.5:
                    p_cam, occ = p3gen._p_cam_out_of_frustum(rng, K), None
                else:
                    p_cam = p3gen._p_cam_in_frustum(rng, K)
                    occ = (_plan_occluder(rng, p_cam, want == "PARTIAL", K)
                           if want != "CLEAR" else None)
                    if want != "CLEAR" and occ is None:
                        continue
                p_w = geometry.transform_point(T_plan, p_cam)
                if p_w[2] - RADIUS <= 0.0:                      # never underground
                    continue
                if float(np.min(np.linalg.norm(body_p - p_w[None, :], axis=1))) - RADIUS < 0.02:
                    continue                                    # never inside a link
                occ_w = (geometry.transform_point(T_plan, occ.centre_cam)
                         if occ is not None else None)
                if occ_w is not None and occ_w[2] - OCC_RADIUS <= 0.0:
                    continue
                plan = (p_cam, p_w, occ, occ_w)
                break
            if plan is None:
                skipped += 1
                continue
            p_cam_plan, p_w, occ, occ_w = plan

            # --- pass 1: the stored frame -------------------------------------------
            _place(target, p_w)
            _park(occluder) if occ_w is None else _place(occluder, occ_w)
            rgb, depth, _ = _grab(Q_PIN)

            # THE AUTHORITY RULE: recompose AFTER the step that produced this frame.
            T_render = _T_now()
            residual_mm = 1000.0 * float(np.linalg.norm(T_render[:3, 3] - CAM_P_PLAN))
            worst_residual_mm = max(worst_residual_mm, residual_mm)
            stale_deltas.append(_stale_sources_delta(T_render[:3, 3]))

            tgt_mask = _red_mask(rgb, depth)
            occ_mask = _green_mask(rgb)

            # --- the visible fraction --------------------------------------------------
            # LD-1 FIX (STEP24). This WAS a ratio of two renders -- the frame as rendered over
            # a second render with the scene occluder parked. The robot was present in BOTH,
            # so self-occlusion cancelled exactly and a target behind the arm with a visible
            # rim scored vf = 1.0: 15 of the 5,000 pilot frames, and a confidence head trained
            # on that label learns to claim range through the arm (STEP22 s2.4, STEP23 s5).
            # `visible_fraction_from_depth` runs the SAME nearest-surface test the analytic
            # path runs, against the rendered DEPTH BUFFER -- so links and scene objects
            # occlude through one implementation. Nothing else in the label contract moves.
            sphere_cam = synthetic.Sphere(
                geometry.transform_point(geometry.invert_transform(T_render), p_w), RADIUS)
            vf, n_vis_depth, n_analytic = synthetic.visible_fraction_from_depth(
                sphere_cam, depth, K)

            # Retained as DIAGNOSTICS only, no longer the label: the old two-render ratio
            # (`vf_two_render`) and the rendered-vs-analytic footprint it was blind to.
            if occ_w is not None:
                _park(occluder)
                rgb_b, depth_b, _ = _grab(Q_PIN)
                n_unocc = int(_red_mask(rgb_b, depth_b).sum())
            else:
                n_unocc = int(tgt_mask.sum())
            n_vis = int(tgt_mask.sum())
            vf_two_render = float(n_vis / n_unocc) if n_unocc > 0 else 0.0
            footprint_ratio = float(n_unocc / n_analytic) if n_analytic else float("nan")

            lab = labels.make_label(p_w, T_render, K, min(vf, 1.0),
                                    width=W, height=H)
            est = baseline_estimate.recover_point_cam(rgb, depth, K, RADIUS)

            rec = {
                "episode_id": ep, "step_id": step, "wanted": want,
                **lab.as_record(), "regime_name": lab.regime.name,
                "cam_pose_residual_mm": residual_mm,
                "horizon_roll_deg": _horizon_roll_deg(T_render),
                "n_target_px": n_vis, "n_unoccluded_px": n_unocc,
                "n_analytic_px": int(n_analytic), "footprint_ratio": footprint_ratio,
                "n_visible_px_depth": int(n_vis_depth), "vf_two_render": vf_two_render,
                "has_occluder": occ_w is not None,
                "target_x_w": float(p_w[0]), "target_y_w": float(p_w[1]), "target_z_w": float(p_w[2]),
                "detected": est is not None,
                **_census(rgb, depth, tgt_mask, occ_mask),
            }
            if est is not None:
                p_cam_true = lab.point_cam
                err = est.point_cam - p_cam_true
                cosang = float(np.dot(est.point_cam, p_cam_true)
                               / max(np.linalg.norm(est.point_cam) * lab.range_m, 1e-12))
                rec.update({
                    "err_mm": float(np.linalg.norm(err) * 1e3),
                    "range_err_mm": float((np.linalg.norm(est.point_cam) - lab.range_m) * 1e3),
                    "recover_bearing_deg": float(np.degrees(np.arccos(np.clip(cosang, -1, 1)))),
                    "du": float(est.uv[0] - lab.uv[0]), "dv": float(est.uv[1] - lab.uv[1]),
                    "n_core_px": est.n_core_px, "core_radius_px": est.core_radius_px,
                })
                if lab.regime == labels.Regime.CLEAR:
                    # CONTRACT TEST 1, the depth-annotator half. The near surface along the
                    # ray through the centre is at z = z_c * (1 - R/||p||). Ray length would
                    # be larger by 1/cos(bearing) -- a TREND, tested as one below.
                    z_analytic = float(p_cam_true[2]) * (1.0 - RADIUS / lab.range_m)
                    ray_len_probe.append((lab.bearing_deg, est.z_reduced_m / z_analytic))
            rows.append(rec)
            census_by_mode[housing_modes[0]].append(rec)
            frames.append({"rgb": rgb, "depth": depth, "label": lab, "T": T_render,
                           "q": Q_PIN[0, left_ids].double().cpu().numpy(),
                           "episode_id": ep, "regime": lab.regime.name,
                           "est_uv": est.uv if est is not None else None})

            # --- the housing A/B, same pose, second census only ----------------------
            if len(housing_modes) > 1:
                _place(occluder, occ_w) if occ_w is not None else _park(occluder)
                set_housing_visible(stage, housing_modes[1] == "visible", quiet=True)
                rgb2, depth2, _ = _grab(Q_PIN)
                census_by_mode[housing_modes[1]].append(
                    _census(rgb2, depth2, _red_mask(rgb2, depth2), _green_mask(rgb2)))
                set_housing_visible(stage, housing_modes[0] == "visible", quiet=True)

        print(f"  ep {ep+1:>3}/{n_ep}  frames {len(rows):>4}  worst residual "
              f"{worst_residual_mm:.3f} mm   t {time.perf_counter()-t_start:.0f}s", flush=True)

    _rolls = np.array([r["horizon_roll_deg"] for r in rows], dtype=np.float64)
    _dev = np.array([_roll_dev_deg(r, ROLL_REF) for r in _rolls])
    print(f"\n  HORIZON ROLL  ref(home) {ROLL_REF:+.1f} deg   dev from ref: "
          f"med {np.median(_dev):5.1f}  p95 {np.percentile(_dev, 95):5.1f}  "
          f"max {_dev.max():5.1f} deg   |dev|>45deg in {np.mean(_dev > 45) * 100:.0f}% of frames")
    print("                roll screen: "
          + ("OFF (full +-180 deg draw)" if args_cli.max_roll_dev_deg is None
             else f"+-{args_cli.max_roll_dev_deg:.0f} deg about home, {roll_rejects} postures "
                  f"rejected pre-settle (free -- FK only, no physics)"))
    print(f"  POSTURE SCREEN  tries/episode: median {np.median(posture_tries):.1f}  "
          f"max {max(posture_tries)}   accepted-placement rate over all tried postures: "
          f"median {np.median(posture_yield):.2f}")
    return report(out, rows, frames, K, census_by_mode, housing_modes,
                  worst_residual_mm, skipped, ray_len_probe, stale_deltas, t_start,
                  posture_tries, posture_yield)


def report(out, rows, frames, K, census_by_mode, housing_modes,
           worst_residual_mm, skipped, ray_len_probe, stale_deltas, t_start,
           posture_tries=(), posture_yield=()) -> int:
    n = len(rows)
    if n == 0:
        print("no frames produced")
        return 1
    eps = sorted({r["episode_id"] for r in rows})
    # --- OOD carve-out (STEP15 §3), before the 80/10/10 ------------------------------
    # One settled posture per episode means horizon roll is constant within an episode,
    # so a roll band is a clean episode-level VIEWPOINT holdout -- the axis STAGE0 §4.6's
    # ">2x OOD error = memorised viewpoints" trigger wants. Band [+120, +156) deg, ~10 %
    # of the circle under the (measured) near-uniform roll. Runs whose episodes never
    # land in the band (small n) degrade gracefully to the old 80/10/10 over everything.
    roll_of = {}
    for r in rows:
        roll_of.setdefault(r["episode_id"], float(r["horizon_roll_deg"]))
    ood_eps = {e for e in eps if 120.0 <= roll_of[e] < 156.0}
    rest = [e for e in eps if e not in ood_eps]
    perm = np.random.default_rng(args_cli.seed + 1).permutation(len(rest))
    n_tr, n_va = int(0.8 * len(rest)), int(0.1 * len(rest))
    split_of = {rest[j]: ("train" if i < n_tr else "val" if i < n_tr + n_va else "test")
                for i, j in enumerate(perm)}
    split_of.update({e: "ood" for e in ood_eps})
    assert set(split_of) == set(eps), "split must cover every episode exactly once"
    for r in rows:
        r["split"] = split_of[r["episode_id"]]
    from collections import Counter as _Counter
    _sc = _Counter(r["split"] for r in rows)
    print(f"  SPLITS (by episode; ood = settled roll in [+120,+156) deg): "
          + "  ".join(f"{k} {_sc.get(k, 0)}" for k in ("train", "val", "test", "ood")))

    np.savez_compressed(
        out / "isaac_smoke.npz",
        rgb=np.stack([f["rgb"] for f in frames]),
        depth=np.stack([f["depth"] for f in frames]).astype(np.float16),
        point_cam_star=np.stack([f["label"].point_cam for f in frames]).astype(np.float32),
        uv_star=np.stack([f["label"].uv for f in frames]).astype(np.float32),
        regime=np.array([int(f["label"].regime) for f in frames], dtype=np.uint8),
        visible_fraction=np.array([f["label"].visible_fraction for f in frames], np.float32),
        position_weight=np.array([f["label"].position_weight for f in frames], np.float32),
        in_frustum=np.array([f["label"].in_frustum for f in frames], dtype=bool),
        T_world_optical=np.stack([f["T"] for f in frames]).astype(np.float32),
        left_q=np.stack([f["q"] for f in frames]).astype(np.float32),
        episode_id=np.array([f["episode_id"] for f in frames], dtype=np.int32),
        split=np.array([split_of[f["episode_id"]] for f in frames]),
        K=K.astype(np.float32),
    )
    keys = sorted({k for r in rows for k in r})
    with (out / "manifest.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader(); w.writerows(rows)

    if args_cli.dump_frames:
        import imageio.v3 as iio
        od = out / "overlays"; od.mkdir(exist_ok=True)
        for i, f in enumerate(frames[:args_cli.dump_frames]):
            k = 6
            img = np.repeat(np.repeat(f["rgb"], k, axis=0), k, axis=1)
            _cross(img, f["label"].uv, k, (255, 255, 255))
            if f["est_uv"] is not None:
                _cross(img, f["est_uv"], k, (0, 0, 0), arm=5)
            iio.imwrite(od / f"{i:02d}_{f['regime']}_r{f['label'].range_m:.2f}m.png", img)

    det = [r for r in rows if r["detected"] and r["regime_name"] == "CLEAR"]
    if not det:
        print("\n  ABORT-WORTHY: not one CLEAR frame produced a detection. The gates cannot be")
        print("  evaluated. Diagnose the render/detect path before reading anything else here.")
        (out / "report.json").write_text(json.dumps(
            {"frames": n, "episodes": len(eps), "clear_detections": 0,
             "overall_pass": False}, indent=2))
        return 1
    st = p3gen.round_trip_stats(det)
    counts = {k: sum(r["regime_name"] == k for r in rows) for k in ("CLEAR", "PARTIAL", "HIDDEN")}
    G, P2 = p3gen.GATES, p3gen.P2

    print("\n" + "=" * 100)
    print(f"P3.5 ISAAC REPLICATION  {n} frames / {len(eps)} episodes  "
          f"({skipped} draws abandoned)  {time.perf_counter()-t_start:.0f}s")
    print("=" * 100)
    print(f"  regime mix   CLEAR {counts['CLEAR']/n:.3f}  PARTIAL {counts['PARTIAL']/n:.3f}"
          f"  HIDDEN {counts['HIDDEN']/n:.3f}   (wanted 0.60 / 0.15 / 0.25)")
    print(f"  detected     {sum(r['detected'] for r in rows)}/{n}  "
          f"({len(det)}/{counts['CLEAR']} of CLEAR)")

    print(f"\n  ROUND TRIP on CLEAR (n={st['n']})            [analytic P3 / P2 Isaac floor]")
    print(f"    3-D      med {st['med_3d_mm']:7.3f} mm  p95 {st['p95_3d_mm']:7.3f} mm"
          f"       [1.603 / {P2['med_3d_mm']}]  [3.640 / {P2['p95_3d_mm']}]")
    print(f"    bearing  med {st['med_bearing_deg']:7.4f} d  p95 {st['p95_bearing_deg']:7.4f} d"
          f"       [0.1281 / {P2['med_bearing_deg']}]")
    print(f"    range    med {st['med_range_mm']:7.3f} mm  p95 {st['p95_range_mm']:7.3f} mm"
          f"       [0.604 / {P2['med_range_mm']}]")
    print(f"    pixel    mean du {st['mean_du_px']:+.4f}  dv {st['mean_dv_px']:+.4f} px"
          f"   median n_core {st['median_n_core_px']:.0f} px")

    verdict = {
        "G1_p95_3d_mm": (st["p95_3d_mm"], G["G1_p95_3d_mm"]),
        "G2_med_3d_mm": (st["med_3d_mm"], G["G2_med_3d_mm"]),
        "G3_p95_bearing_deg": (st["p95_bearing_deg"], G["G3_p95_bearing_deg"]),
        "G4_p95_range_mm": (st["p95_range_mm"], G["G4_p95_range_mm"]),
        "G5_mean_du_px": (abs(st["mean_du_px"]), G["G5_mean_pixel_bias_px"]),
        "G5_mean_dv_px": (abs(st["mean_dv_px"]), G["G5_mean_pixel_bias_px"]),
        "G6_cam_pose_residual_mm": (worst_residual_mm, CAM_POSE_RESIDUAL_BOUND_MM),
    }
    print("\n  PRE-REGISTERED GATES (unchanged from P3_LABEL_SPEC §7; G6 = contract §7.2)")
    ok = True
    for name, (got, bar) in verdict.items():
        p = got <= bar; ok &= p
        print(f"    {name:<26}{got:9.4f}  <=  {bar:7.4f}   {'PASS' if p else 'FAIL'}")
    early = st["med_3d_mm"] > p3gen.EARLY_ABORT_MED_MM
    print(f"    early-abort (med<=9.5 mm)  {st['med_3d_mm']:9.4f}               "
          f"{'FAIL' if early else 'PASS'}")

    print("\n  CONTRACT TEST 1 -- RGB not BGR, depth is image-plane not ray length")
    chan = []
    for f in frames:
        d0 = baseline_estimate.detect_red_blob(f["rgb"], f["depth"])
        if d0 is not None:
            chan.append([float(f["rgb"][..., c][d0.mask].mean()) for c in range(3)])
    mr, mg, mb = np.array(chan).mean(axis=0)
    print(f"    mean target colour  R {mr:6.1f}  G {mg:6.1f}  B {mb:6.1f}   "
          f"{'PASS (R dominates)' if mr > max(mg, mb) + 20 else 'FAIL -- channel order'}")
    if ray_len_probe:
        rl = np.array(ray_len_probe)
        lo = rl[rl[:, 0] < 15.0][:, 1]; hi = rl[rl[:, 0] > 35.0][:, 1]
        if len(lo) and len(hi):
            drift = float(np.median(hi) - np.median(lo))
            pred = float(1.0 / math.cos(math.radians(45.0)) - 1.0)
            print(f"    z_meas/z_analytic   bearing<15d {np.median(lo):.4f} (n={len(lo)})   "
                  f"bearing>35d {np.median(hi):.4f} (n={len(hi)})")
            print(f"    trend {drift:+.4f}   ray-length would give about {pred:+.3f}   "
                  f"{'PASS (flat)' if abs(drift) < 0.05 else 'FAIL -- looks like ray length'}")

    print("\n  CONTRACT TEST 5 -- camera pose provenance")
    sd = np.array(stale_deltas, dtype=np.float64)
    print(f"    cam_pose_residual_mm (render vs settled plan): worst {worst_residual_mm:.4f} mm"
          f"   bound {CAM_POSE_RESIDUAL_BOUND_MM}   [P2 fixed pipeline: 0.1803]")
    with np.errstate(invalid="ignore"):
        print(f"    |composed - cam.data.pos_w|        median {np.nanmedian(sd[:,0]):9.3f} mm")
        print(f"    |composed - camera prim USD xform| median {np.nanmedian(sd[:,1]):9.3f} mm")
    print("    (reported, not asserted: update_latest_camera_pose=True, so cam.data.pos_w may")
    print("     be fresh. What must hold is that the LABEL never depends on it -- structural.)")

    print("\n  WHAT IS ACTUALLY IN THE FRAME -- the audit's missing measurement")
    print(f"    {'housing':<10}{'finite depth':>14}{'target':>9}{'occluder':>10}"
          f"{'structure':>11}{'near-field':>12}{'min struct z':>14}")
    census_json = {}
    for m in housing_modes:
        c = census_by_mode[m]
        if not c:
            continue
        agg = {k: float(np.nanmean([x[k] for x in c]))
               for k in ("frac_finite_depth", "frac_target_px", "frac_occluder_px",
                         "frac_structure_px", "frac_near_field_px", "min_structure_depth_m")}
        census_json[m] = agg
        print(f"    {m:<10}{agg['frac_finite_depth']*100:13.2f}%{agg['frac_target_px']*100:8.3f}%"
              f"{agg['frac_occluder_px']*100:9.3f}%{agg['frac_structure_px']*100:10.2f}%"
              f"{agg['frac_near_field_px']*100:11.2f}%{agg['min_structure_depth_m']:13.3f} m")
    print(f"    reference: the analytic P3 set is 0.697 % finite depth and 0.00 % structure;")
    print(f"               P2's saved 154x112 figures measured 6.4 % non-target structure.")

    fr = np.array([r["footprint_ratio"] for r in rows if np.isfinite(r["footprint_ratio"])])
    print(f"\n  RENDERED vs ANALYTIC target footprint (unoccluded): median {np.median(fr):.3f}"
          f"  p5 {np.percentile(fr,5):.3f}  p95 {np.percentile(fr,95):.3f}")
    print("    < 1 means the robot occludes the target or it clips the frame edge; it also")
    print("    absorbs any renderer-vs-analytic rasterisation difference. Diagnostic only --")
    print("    `visible_fraction` is the two-render ratio, not this.")

    print("\n  DEPTH-REDUCTION METHODS on the rendered frames (contract §6.2)")
    print(f"    {'method':<20}{'med 3-D mm':>12}{'p95 3-D mm':>12}{'med |range| mm':>16}{'med n_px':>10}")
    methods = {}
    for m in depth_reduce.METHODS:
        mr_ = []
        for f in frames:
            if f["regime"] != "CLEAR":
                continue
            e = baseline_estimate.recover_point_cam(f["rgb"], f["depth"], K, RADIUS, method=m)
            if e is None:
                continue
            mr_.append({"err_mm": float(np.linalg.norm(e.point_cam - f["label"].point_cam) * 1e3),
                        "range_err_mm": float(np.linalg.norm(e.point_cam) - f["label"].range_m) * 1e3,
                        "n_core_px": e.n_core_px})
        s = p3gen.round_trip_stats(mr_)
        methods[m] = s
        if s.get("n"):
            print(f"    {m:<20}{s['med_3d_mm']:12.3f}{s['p95_3d_mm']:12.3f}"
                  f"{s['med_range_mm']:16.3f}{s['median_n_core_px']:10.0f}")
    fm = methods.get(depth_reduce.METHOD_FULL_MASK_MEDIAN, {})
    if fm.get("n"):
        print(f"\n  ESTIMATOR-MATCHED CROSS-CHECK vs P2 (the step-8 comparison)")
        print(f"    full_mask_median range med {fm['med_range_mm']:.3f} mm  vs P2 "
              f"{P2['med_range_mm']} mm   ratio {fm['med_range_mm']/P2['med_range_mm']:.3f}")
        print(f"    bearing med {st['med_bearing_deg']:.4f} d  vs P2 {P2['med_bearing_deg']} d"
              f"   ratio {st['med_bearing_deg']/P2['med_bearing_deg']:.3f}")

    (out / "report.json").write_text(json.dumps({
        "frames": n, "episodes": len(eps), "seed": args_cli.seed, "skipped": skipped,
        "housing_modes": housing_modes, "regime_counts": counts,
        "round_trip_clear": st, "methods": methods, "census": census_json,
        "gates": {k: {"value": v[0], "bar": v[1], "pass": bool(v[0] <= v[1])}
                  for k, v in verdict.items()},
        "worst_cam_pose_residual_mm": worst_residual_mm,
        "footprint_ratio": {"median": float(np.median(fr)), "p5": float(np.percentile(fr, 5)),
                            "p95": float(np.percentile(fr, 95))},
        "overall_pass": bool(ok and not early), "p2_reference": P2,
        "posture_screen": {
            "tries_per_episode_median": float(np.median(posture_tries)) if len(posture_tries) else None,
            "tries_per_episode_max": int(max(posture_tries)) if len(posture_tries) else None,
            "placement_yield_median": float(np.median(posture_yield)) if len(posture_yield) else None,
        },
    }, indent=2))
    print(f"\n  OVERALL: {'PASS' if ok and not early else 'FAIL'}")
    print(f"  wrote {out}/isaac_smoke.npz, manifest.csv, report.json, overlays/")
    return 0 if (ok and not early) else 1


if __name__ == "__main__":
    # `simulation_app.close()` SPINS on this stack -- measured 2026-08-30: the probe finished
    # its work in ~13 s and then burned 20 minutes at ~2.4 cores inside shutdown, emitting
    # "RunLoopRunner: threads failed to stop" and "Module remained loaded after unload
    # request". Every artefact is written and closed inside `report()` before it returns, so
    # there is nothing left to flush but stdout. Flush it and hard-exit rather than hand the
    # process to a shutdown path that does not terminate.
    code = 1
    try:
        code = main()
    except BaseException:
        import traceback
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
