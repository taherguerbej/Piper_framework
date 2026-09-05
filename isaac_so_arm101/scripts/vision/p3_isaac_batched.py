"""P4 MAIN-SET GENERATOR, BATCHED (STEP43, 2026-09-04) -- `p3_isaac_replication.py`'s recipe on N envs.

WHAT IS THE SAME (the label contract, frame for frame):
  * one dual-Piper per env at a 0.9-envelope left posture, right arm at default; teleport + settle
    180 physics steps (>= 5 tau) gated on FINITE-DIFFERENCED optical-origin motion, never
    `data.joint_vel`; the frame is rendered with the SETTLED joint state pinned (`Q_PIN`), never
    the command (the 41 mm sag trap, 2026-08-30);
  * the camera pose is COMPOSED from PhysX `body_pos_w/quat_w` of left_link6 + the URDF optical
    offset, never `cam.data.pos_w` nor the prim's USD transform (stale, 2026-08-14);
  * target and occluder are kinematic spheres placed per frame; regime mix 60/15/25; the PARTIAL
    occluder is planned analytically (`_plan_occluder`, fixed radius) and the label's
    `visible_fraction` is measured from the rendered DEPTH BUFFER (LD-1 fix, STEP24), so links
    and scene objects occlude through one implementation; `labels.make_label` forward from truth;
  * the ZED housing is hidden (the URDF puts the lens inside the housing solid);
  * splits by episode, ood = settled horizon roll in [+120, +156) deg, 80/10/10 over the rest;
  * the npz schema is the pilot's (`isaac_smoke.npz` keys), the manifest columns the pilot's.

WHAT CHANGES, and is stated:
  * N envs, one TiledCamera; the settle is shared by N postures at once (that was the per-frame
    cost: 180 steps per 10 frames); per-frame: one physics step + `settle_renders` renders for N
    frames at once; labelling stays per frame on the CPU.
  * RNG: ONE STREAM PER ENV, `default_rng(SeedSequence([seed, env]))`, each env carrying its own
    exactly-allocated 60/15/25 schedule over its own frames; the posture-probe stream is
    `SeedSequence([seed, 977, env, episode])`. Different draws from the pilot's single stream --
    the gate is statistical (STEP15 bands), not bit identity.
  * `--range-envelope pilot|deploy`: `pilot` = the P0.5 grid (DISTANCES x REGIONS, +-4 %), for
    the gate run against the LD-1 pilot; `deploy` = the V3.1 (m)/STEP43 envelope on the TARGET
    RANGE ||p_cam||: 90 % U(0.30, 1.00) m, 10 % U(1.00, 1.20) m, nothing beyond; direction from
    the same region grid. The pilot's stream reaches 2.58 m through out-of-frustum lateral
    offsets; `deploy` draws the range first, so nothing lands beyond 1.20 m.
  * `--principal-point nominal|zed`: IsaacLab's renderer IGNORES aperture offsets and reports
    cx, cy at the image centre (`camera.py:_update_intrinsic_matrices`, "currently rendering does
    not use aperture offsets"). `zed` therefore renders (W+2|dx|) x (H+2|dy|) with the SAME fx and
    crops so the principal point lands at (W/2+dx, H/2+dy) with integer dx, dy: for the real ZED
    scaled to 224x126 that is (112, 65) vs its (112.42, 65.05) -- residual 0.42 / 0.05 px, printed.
    Labels and K follow the CROPPED frame. Contract test 3 (live K vs expected) is run on the
    rendered frame and then on the cropped K.
  * the housing A/B and the two-render `vf_two_render` diagnostic are not carried (the label no
    longer uses either); `n_unoccluded_px` / `vf_two_render` are absent from the manifest.
  * a posture that fails the settle/placement gate is redrawn for THAT env only (up to
    `--posture-rounds` re-settles of the whole batch); an env still failing sits the episode out
    (counted as `episodes_skipped`), instead of the single-env script's ABORT.

Cost is reported per frame with its split (settle / plan / render+readback / label) and
extrapolated to `--extrapolate-frames`, together with the GPU power limit read from nvidia-smi.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--num-envs", type=int, default=64)
parser.add_argument("--frames", type=int, default=5000, help="total frames wanted (rounded to episodes x envs x frames-per-episode)")
parser.add_argument("--frames-per-episode", type=int, default=10)
parser.add_argument("--seed", type=int, default=20260904)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--range-envelope", choices=["pilot", "deploy"], default="deploy")
parser.add_argument("--principal-point", choices=["nominal", "zed"], default="zed")
parser.add_argument("--zed-k", type=str, default="183.23,240.9,139.4,480,270", help="real ZED fx,cx,cy,W,H from camera_info; scaled to the pinned resolution")
parser.add_argument("--settle-renders", type=int, default=3)
parser.add_argument("--env-spacing", type=float, default=24.0, help=">= far clip (20 m) so no neighbour robot is in any frame")
parser.add_argument("--posture-rounds", type=int, default=6)
parser.add_argument("--max-roll-dev-deg", type=float, default=None)
parser.add_argument("--dump-frames", type=int, default=12)
parser.add_argument("--extrapolate-frames", type=int, default=150000)
parser.add_argument("--pilot-report", type=Path, default=Path("/mnt/data/datasets/p4/pilot_5k_ld1/report.json"))
parser.add_argument("--antialiasing", choices=["Off", "FXAA", "TAA", "DLSS", "DLAA"], default="Off")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from pxr import UsdGeom  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import isaaclab.utils.math as math_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import TiledCameraCfg  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402
from isaaclab.sim.simulation_cfg import RenderCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO / "scripts" / "vision"))
from isaac_so_arm101.bridge import action_space  # noqa: E402
from isaac_so_arm101.perception import baseline_estimate, fk, geometry, labels, synthetic  # noqa: E402
from isaac_so_arm101.robots.dual_piper import DUAL_PIPER_CFG  # noqa: E402
from isaac_so_arm101.training.dual_piper_vision_env_cfg import (  # noqa: E402
    CAMERA_HORIZONTAL_APERTURE, TARGET_MARKER_COLOR, TARGET_MARKER_RADIUS,
    URDF_OPTICAL_OFFSET_POS, URDF_OPTICAL_OFFSET_QUAT, _focal_length_for_half_fov)
import p3_generate_smoke_dataset as p3gen  # noqa: E402

W, H = labels.IMAGE_WIDTH, labels.IMAGE_HEIGHT
p3gen.IMG_W, p3gen.IMG_H = W, H
HALF_FOV_DEG = labels.HALF_FOV_DEG
FOCAL_LENGTH = _focal_length_for_half_fov(HALF_FOV_DEG, CAMERA_HORIZONTAL_APERTURE)
RADIUS = TARGET_MARKER_RADIUS
DEPTH_ANNOTATOR = "distance_to_image_plane"
CLIP_RANGE = (0.01, 20.0)
OCC_RADIUS, OCC_COLOR, NEAR_FIELD_M = 0.045, (0.10, 0.55, 0.20), 0.15
SETTLE_STEPS, SETTLE_TAIL_STEPS, SETTLE_TOL_MM = 180, 50, 0.02
AA_SETTING, AA_MAP = "/rtx/post/aa/op", {"off": 0, "taa": 1, "fxaa": 2, "dlss": 3, "dlaa": 4}
# STEP15 s2 pre-registered accept bands (episode bootstrap of the Step 13 baseline, B = 4000) and hard bars
BANDS = {"G1_p95_3d_mm": (1.9834, 2.5210, 6.690), "G2_med_3d_mm": (0.9542, 1.1428, 4.739),
         "G3_p95_bearing_deg": (0.1820, 0.2124, 0.3721), "G4_p95_range_mm": (1.3591, 1.8553, 6.444),
         "G5_mean_du_px": (-0.0248, 0.0295, 0.15), "G5_mean_dv_px": (-0.0080, 0.0273, 0.15)}
DEPLOY_RANGE = {"dense": (0.30, 1.00), "sparse": (1.00, 1.20), "sparse_frac": 0.10}

# ------------------------------------------------------------------ principal point (m)
def principal_point_plan():
    """Rendered size and crop origin so the cropped K has the wanted integer principal point."""
    if args_cli.principal_point == "nominal":
        return W, H, 0, 0, (W / 2, H / 2), (W / 2, H / 2)
    fx0, cx0, cy0, W0, H0 = (float(v) for v in args_cli.zed_k.split(","))
    s = W / W0
    assert abs(H0 * s - H) < 1e-6, f"the ZED frame {W0}x{H0} scaled to width {W} is not {H} rows"
    cx_t, cy_t = cx0 * s, cy0 * s
    dx, dy = int(round(cx_t - W / 2)), int(round(cy_t - H / 2))
    return W + 2 * abs(dx), H + 2 * abs(dy), abs(dx) - dx, abs(dy) - dy, (W / 2 + dx, H / 2 + dy), (cx_t, cy_t)

RW, RH, CROP_X0, CROP_Y0, PP_INT, PP_ZED = principal_point_plan()

def _force_antialiasing(mode):
    import carb, omni.replicator.core as rep
    rep.settings.set_render_rtx_realtime(antialiasing=mode)
    got = carb.settings.get_settings().get(AA_SETTING)
    if got != AA_MAP[mode.lower()]:
        raise SystemExit(f"ABORT: antialiasing did not take ({AA_SETTING} = {got!r})")
    return got

@configclass
class SceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0))
    robot = DUAL_PIPER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    target = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/P3Target",
        spawn=sim_utils.SphereCfg(radius=RADIUS, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=TARGET_MARKER_COLOR, metallic=0.0, roughness=0.9),
                                  rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True), mass_props=sim_utils.MassPropertiesCfg(mass=1e-4)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -50.0)))
    occluder = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/P3Occluder",
        spawn=sim_utils.SphereCfg(radius=OCC_RADIUS, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=OCC_COLOR, metallic=0.0, roughness=0.9),
                                  rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True), mass_props=sim_utils.MassPropertiesCfg(mass=1e-4)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -50.0)))
    cam = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/left_link6/p3_cam", update_period=0.0, width=RW, height=RH,
        data_types=["rgb", DEPTH_ANNOTATOR],
        spawn=sim_utils.PinholeCameraCfg(focal_length=FOCAL_LENGTH, horizontal_aperture=CAMERA_HORIZONTAL_APERTURE,
                                         vertical_aperture=CAMERA_HORIZONTAL_APERTURE * RH / RW, clipping_range=CLIP_RANGE),
        offset=TiledCameraCfg.OffsetCfg(pos=tuple(float(v) for v in URDF_OPTICAL_OFFSET_POS), rot=tuple(float(v) for v in URDF_OPTICAL_OFFSET_QUAT), convention="ros"))

# ------------------------------------------------------------------ samplers (per-env rng)
def _dir_in_frustum(rng, K):
    tan_h = math.tan(math.radians(HALF_FOV_DEG)); tan_v = (0.5 * H) / K[1, 1]
    _, ax_lo, ax_hi, ay_lo, ay_hi = p3gen.REGIONS[int(rng.integers(len(p3gen.REGIONS)))]
    fx_frac = float(rng.uniform(ax_lo, ax_hi)) * float(rng.choice([-1.0, 1.0]))
    fy_frac = float(rng.uniform(ay_lo, ay_hi)) * float(rng.choice([-1.0, 1.0]))
    return np.array([fx_frac * tan_h, fy_frac * tan_v, 1.0])

def _dir_out_of_frustum(rng, K):
    tan_h = math.tan(math.radians(HALF_FOV_DEG)); tan_v = (0.5 * H) / K[1, 1]
    if rng.random() < 0.2:
        return np.array([rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), -1.0])
    over = float(rng.uniform(1.15, 2.5))
    if rng.random() < 0.5:
        return np.array([over * tan_h * rng.choice([-1.0, 1.0]), rng.uniform(-0.5, 0.5) * tan_v, 1.0])
    return np.array([rng.uniform(-0.5, 0.5) * tan_h, over * tan_v * rng.choice([-1.0, 1.0]), 1.0])

def _deploy_range(rng):
    if rng.random() < DEPLOY_RANGE["sparse_frac"]:
        return float(rng.uniform(*DEPLOY_RANGE["sparse"]))
    return float(rng.uniform(*DEPLOY_RANGE["dense"]))

def p_cam_in(rng, K):
    if args_cli.range_envelope == "pilot":
        return p3gen._p_cam_in_frustum(rng, K)
    d = _dir_in_frustum(rng, K); return d / np.linalg.norm(d) * _deploy_range(rng)

def p_cam_out(rng, K):
    if args_cli.range_envelope == "pilot":
        return p3gen._p_cam_out_of_frustum(rng, K)
    d = _dir_out_of_frustum(rng, K); return d / np.linalg.norm(d) * _deploy_range(rng)

def _plan_occluder(rng, p_cam, want_partial, K):
    z_occ = float(p_cam[2]) * float(rng.uniform(0.45, 0.80))
    centre_on_ray = p_cam * (z_occ / float(p_cam[2]))
    for _ in range(40):
        off = (rng.uniform(-1.6, 1.6) if want_partial else rng.uniform(-0.25, 0.25)) * OCC_RADIUS
        axis = np.array([1.0, 0.0, 0.0]) if rng.random() < 0.5 else np.array([0.0, 1.0, 0.0])
        occ = synthetic.Sphere(centre_on_ray + axis * off, OCC_RADIUS, color=OCC_COLOR)
        vf = synthetic.render_sphere_view(synthetic.Sphere(p_cam, RADIUS), K, occluders=(occ,)).visible_fraction
        if want_partial and labels.TAU_LO <= vf <= labels.TAU_HI:
            return occ
        if not want_partial and vf < labels.TAU_LO:
            return occ
    return None

def _red_mask(rgb, depth):
    det = baseline_estimate.detect_red_blob(rgb, depth, strict=False)
    return det.mask if det is not None else np.zeros(depth.shape, dtype=bool)

def _green_mask(rgb):
    g, r, b = (rgb[..., i].astype(np.int16) for i in (1, 0, 2))
    return (g > np.maximum(r, b) + 10) & (g > 40)

def _census(rgb, depth, tgt_mask, occ_mask):
    finite = np.isfinite(depth) & (depth > 0); other = finite & ~tgt_mask & ~occ_mask; near = other & (depth < NEAR_FIELD_M)
    return {"frac_finite_depth": float(finite.mean()), "frac_target_px": float(tgt_mask.mean()), "frac_occluder_px": float(occ_mask.mean()),
            "frac_structure_px": float(other.mean()), "frac_near_field_px": float(near.mean()), "n_structure_px": int(other.sum()),
            "n_near_field_px": int(near.sum()), "min_structure_depth_m": float(depth[other].min()) if other.any() else float("nan")}

def _horizon_roll_deg(T):
    R = np.asarray(T, dtype=np.float64)[:3, :3]; d = R.T @ np.array([0.0, 0.0, -1.0])
    return float(np.degrees(np.arctan2(d[0], d[1])))

def _roll_dev_deg(roll, ref):
    return abs((roll - ref + 180.0) % 360.0 - 180.0)

def _power_cap():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=name,power.limit,power.default_limit,power.max_limit", "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip()
        return o
    except Exception as e:  # noqa: BLE001
        return f"nvidia-smi unavailable ({e})"

def _cross(img, uv, k, colour, arm=8):
    if uv is None or not np.all(np.isfinite(uv)):
        return
    hh, ww = img.shape[:2]; cu, cv = int(round(uv[0] * k)), int(round(uv[1] * k))
    for d in range(-arm, arm + 1):
        if 0 <= cv < hh and 0 <= cu + d < ww: img[cv, cu + d] = colour
        if 0 <= cv + d < hh and 0 <= cu < ww: img[cv + d, cu] = colour

# ------------------------------------------------------------------ main
def main() -> int:
    t0 = time.perf_counter()
    N = args_cli.num_envs
    sim = SimulationContext(SimulationCfg(dt=1.0 / 60.0, device=args_cli.device, render=RenderCfg(antialiasing_mode=args_cli.antialiasing)))
    aa_op = _force_antialiasing(args_cli.antialiasing)
    scene = InteractiveScene(SceneCfg(num_envs=N, env_spacing=args_cli.env_spacing))
    stage = sim.stage
    print("=" * 100); print(f"P4 MAIN-SET GENERATOR, BATCHED -- N = {N} envs, spacing {args_cli.env_spacing} m"); print("=" * 100)
    print(f"  antialiasing '{args_cli.antialiasing}' verified ({AA_SETTING} = {aa_op})")
    n_hidden = 0
    for n in range(N):
        prim = stage.GetPrimAtPath(f"/World/envs/env_{n}/Robot/left_zed_camera_center/visuals")
        if prim.IsValid():
            UsdGeom.Imageable(prim).MakeInvisible(); n_hidden += 1
    print(f"  ZED housing visual HIDDEN in {n_hidden}/{N} envs")
    sim.reset()
    robot, target, occluder, cam = scene["robot"], scene["target"], scene["occluder"], scene["cam"]
    bid = robot.body_names.index("left_link6")
    dev, dtp = robot.data.joint_pos.device, robot.data.joint_pos.dtype
    off_p = torch.tensor([URDF_OPTICAL_OFFSET_POS], device=dev, dtype=dtp).expand(N, 3)
    off_q = torch.tensor([URDF_OPTICAL_OFFSET_QUAT], device=dev, dtype=dtp).expand(N, 4)
    left_ids = [robot.joint_names.index(f"left_joint{i}") for i in range(1, 7)]
    env = action_space.training_envelope(arm="left")
    dt = sim.get_physics_dt()
    print(f"  left 0.9 envelope from {env.source}, factor {env.factor}")
    print(f"  camera: pinned {W}x{H}, RENDERED {RW}x{RH}, crop origin ({CROP_X0},{CROP_Y0}), focal {FOCAL_LENGTH:.6f} cm; principal point '{args_cli.principal_point}' -> "
          f"cropped ({PP_INT[0]:.2f},{PP_INT[1]:.2f}); target ({PP_ZED[0]:.2f},{PP_ZED[1]:.2f}); residual ({PP_INT[0]-PP_ZED[0]:+.2f},{PP_INT[1]-PP_ZED[1]:+.2f}) px")
    print(f"  range envelope '{args_cli.range_envelope}': " + (f"P0.5 grid DISTANCES {p3gen.DISTANCES} x REGIONS, +-4 %" if args_cli.range_envelope == "pilot" else f"{DEPLOY_RANGE}"))

    def frames_now():
        lp, lq = robot.data.body_pos_w[:, bid, :], robot.data.body_quat_w[:, bid, :]
        cp, cq = math_utils.combine_frame_transforms(lp, lq, off_p, off_q)
        return cp.double().cpu().numpy(), math_utils.matrix_from_quat(cq).double().cpu().numpy()

    def T_now():
        p, R = frames_now(); T = np.tile(np.eye(4), (N, 1, 1)); T[:, :3, :3] = R; T[:, :3, 3] = p
        return T

    def phys_step(q_hold):
        robot.set_joint_position_target(q_hold); robot.write_data_to_sim(); scene.write_data_to_sim(); sim.step(); scene.update(dt)

    def settle(q_full):
        robot.write_joint_state_to_sim(q_full, torch.zeros_like(q_full))
        for _ in range(12):
            phys_step(q_full)
        prev = frames_now()[0]; tail = np.zeros((SETTLE_STEPS - 12, N))
        for i in range(SETTLE_STEPS - 12):
            phys_step(q_full); now = frames_now()[0]; tail[i] = 1000.0 * np.linalg.norm(now - prev, axis=1); prev = now
        return tail[-SETTLE_TAIL_STEPS:].max(axis=0)

    def write_spheres(asset, pos_w, active):
        st = asset.data.default_root_state.clone()
        st[:, 0:3] = torch.tensor(np.where(active[:, None], pos_w, np.array([0.0, 0.0, -50.0])), device=st.device, dtype=st.dtype)
        st[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=st.device, dtype=st.dtype); st[:, 7:] = 0.0
        asset.write_root_state_to_sim(st)

    def grab(q_pin):
        robot.write_joint_state_to_sim(q_pin, torch.zeros_like(q_pin)); scene.write_data_to_sim(); sim.step(); scene.update(dt)
        for _ in range(args_cli.settle_renders):
            sim.render(); cam.update(dt, force_recompute=True)
        sim.render(); cam.update(dt, force_recompute=True)
        rgb = cam.data.output["rgb"][..., :3].detach().cpu().numpy().astype(np.uint8)
        depth = np.squeeze(cam.data.output[DEPTH_ANNOTATOR].detach().cpu().numpy(), axis=-1).astype(np.float32)
        rgb = rgb[:, CROP_Y0:CROP_Y0 + H, CROP_X0:CROP_X0 + W]; depth = depth[:, CROP_Y0:CROP_Y0 + H, CROP_X0:CROP_X0 + W]
        K_r = cam.data.intrinsic_matrices[0].double().cpu().numpy().copy()
        K_c = K_r.copy(); K_c[0, 2] -= CROP_X0; K_c[1, 2] -= CROP_Y0
        return rgb, depth, K_r, K_c

    # ---- home settle + contract test 3 (live K)
    q_home = robot.data.default_joint_pos.clone()
    tail = settle(q_home)
    print(f"\n  HOME SETTLE  tail max over envs {tail.max():.5f} mm/step (tol {SETTLE_TOL_MM})")
    if tail.max() > SETTLE_TOL_MM:
        raise SystemExit("ABORT: an arm is still moving at home -- the P0.5 defect.")
    _, _, K_r, K = grab(robot.data.joint_pos.clone())
    K_exp_r = labels.default_intrinsics(RW, RH); dK = float(np.abs(K_r - K_exp_r).max())
    print(f"  LIVE INTRINSICS (contract test 3): rendered fx {K_r[0,0]:.4f} (expect {K_exp_r[0,0]:.4f}) cx,cy {K_r[0,2]:.2f},{K_r[1,2]:.2f}  max|dK| {dK:.5f}")
    if dK > 0.05:
        raise SystemExit(f"ABORT: live K disagrees with labels.default_intrinsics({RW},{RH}) by {dK:.4f}")
    print(f"  CROPPED K: fx {K[0,0]:.4f} cx,cy {K[0,2]:.2f},{K[1,2]:.2f}  (pilot K cx,cy {W/2:.1f},{H/2:.1f})")
    assert abs(K[0, 2] - PP_INT[0]) < 1e-6 and abs(K[1, 2] - PP_INT[1]) < 1e-6
    K_all = cam.data.intrinsic_matrices.double().cpu().numpy(); assert np.abs(K_all - K_all[0]).max() < 1e-9, "envs disagree on K"
    ROLL_REF = _horizon_roll_deg(T_now()[0])

    # ---- plan
    fpe = args_cli.frames_per_episode
    n_ep = max(1, int(math.ceil(args_cli.frames / (N * fpe))))
    frames_per_env = n_ep * fpe
    rngs = [np.random.default_rng(np.random.SeedSequence([args_cli.seed, n])) for n in range(N)]
    schedules = []
    for n in range(N):
        exact = {k: p3gen.MIX[k] * frames_per_env for k in p3gen.MIX}; alloc = {k: int(math.floor(v)) for k, v in exact.items()}
        for k in sorted(p3gen.MIX, key=lambda k: exact[k] - alloc[k], reverse=True):
            if sum(alloc.values()) >= frames_per_env: break
            alloc[k] += 1
        sch = [k for k, n_k in alloc.items() for _ in range(n_k)]; rngs[n].shuffle(sch); schedules.append(sch)
    print(f"\n  PLAN  {n_ep} batched episodes x {N} envs x {fpe} frames = {n_ep * N * fpe} frames; mix {p3gen.MIX} allocated exactly per env; one rng stream per env (SeedSequence([seed, env]))")

    out = args_cli.out; out.mkdir(parents=True, exist_ok=True)
    rows, frames = [], []
    worst_residual_mm, skipped, episodes_skipped, roll_rejects = 0.0, 0, 0, 0
    posture_tries, posture_yield = [], []
    tm = {"settle": 0.0, "plan": 0.0, "render": 0.0, "label": 0.0}
    body_np = None
    for ep in range(n_ep):
        t_ep = time.perf_counter()
        accepted = np.zeros(N, dtype=bool); tries = np.zeros(N, dtype=int)
        q_full = q_home.clone(); T_plan = None
        for rnd in range(args_cli.posture_rounds):
            for n in np.where(~accepted)[0]:
                for _ in range(600 if args_cli.max_roll_dev_deg is not None else 1):
                    a = rngs[n].random(6) * 2.0 - 1.0; q_des = env.to_q_des(a)
                    if args_cli.max_roll_dev_deg is None: break
                    roll_cmd = _horizon_roll_deg(fk.left_base_to_link6(np.asarray(q_des, dtype=np.float64)) @ geometry.T_link6_optical())
                    if _roll_dev_deg(roll_cmd, ROLL_REF) <= args_cli.max_roll_dev_deg: break
                    roll_rejects += 1
                q_full[n, left_ids] = torch.tensor(q_des, device=dev, dtype=dtp); tries[n] += 1
            ts = time.perf_counter(); tail = settle(q_full); tm["settle"] += time.perf_counter() - ts
            T_try = T_now(); body_np = robot.data.body_pos_w.double().cpu().numpy()
            for n in np.where(~accepted)[0]:
                if tail[n] > SETTLE_TOL_MM: continue
                probe = np.random.default_rng(np.random.SeedSequence([args_cli.seed, 977, n, ep])); n_ok = 0
                for _ in range(20):
                    pw = geometry.transform_point(T_try[n], p_cam_in(probe, K))
                    if pw[2] - RADIUS > 0.0 and float(np.min(np.linalg.norm(body_np[n] - pw[None, :], axis=1))) - RADIUS >= 0.02: n_ok += 1
                posture_yield.append(n_ok / 20.0)
                if n_ok >= 8: accepted[n] = True
            if accepted.all(): break
        posture_tries.extend(tries.tolist()); episodes_skipped += int((~accepted).sum())
        T_plan = T_now(); CAM_P_PLAN = T_plan[:, :3, 3].copy(); Q_PIN = robot.data.joint_pos.clone()
        body_np = robot.data.body_pos_w.double().cpu().numpy(); q_left_np = Q_PIN[:, left_ids].double().cpu().numpy()
        for step in range(fpe):
            tp = time.perf_counter()
            tgt_w = np.zeros((N, 3)); occ_w_all = np.zeros((N, 3)); has_t = np.zeros(N, dtype=bool); has_o = np.zeros(N, dtype=bool); wants = [None] * N; occ_plan = [None] * N
            for n in range(N):
                if not accepted[n]: continue
                want = schedules[n][ep * fpe + step]; rng = rngs[n]; plan = None
                for _try in range(60):
                    if want == "HIDDEN" and rng.random() < 0.5:
                        p_cam, occ = p_cam_out(rng, K), None
                    else:
                        p_cam = p_cam_in(rng, K)
                        occ = _plan_occluder(rng, p_cam, want == "PARTIAL", K) if want != "CLEAR" else None
                        if want != "CLEAR" and occ is None: continue
                    p_w = geometry.transform_point(T_plan[n], p_cam)
                    if p_w[2] - RADIUS <= 0.0: continue
                    if float(np.min(np.linalg.norm(body_np[n] - p_w[None, :], axis=1))) - RADIUS < 0.02: continue
                    o_w = geometry.transform_point(T_plan[n], occ.centre_cam) if occ is not None else None
                    if o_w is not None and o_w[2] - OCC_RADIUS <= 0.0: continue
                    plan = (p_w, o_w); break
                if plan is None: skipped += 1; continue
                has_t[n] = True; tgt_w[n] = plan[0]; wants[n] = want
                if plan[1] is not None: has_o[n] = True; occ_w_all[n] = plan[1]
            write_spheres(target, tgt_w, has_t); write_spheres(occluder, occ_w_all, has_o)
            tm["plan"] += time.perf_counter() - tp
            tr = time.perf_counter(); rgb_all, depth_all, _, _ = grab(Q_PIN); T_render = T_now(); tm["render"] += time.perf_counter() - tr
            tl = time.perf_counter()
            for n in range(N):
                if not has_t[n]: continue
                rgb, depth, p_w, T_r = rgb_all[n], depth_all[n], tgt_w[n], T_render[n]
                residual_mm = 1000.0 * float(np.linalg.norm(T_r[:3, 3] - CAM_P_PLAN[n])); worst_residual_mm = max(worst_residual_mm, residual_mm)
                tgt_mask = _red_mask(rgb, depth); occ_mask = _green_mask(rgb)
                sphere_cam = synthetic.Sphere(geometry.transform_point(geometry.invert_transform(T_r), p_w), RADIUS)
                vf, n_vis_depth, n_analytic = synthetic.visible_fraction_from_depth(sphere_cam, depth, K)
                lab = labels.make_label(p_w, T_r, K, min(vf, 1.0), width=W, height=H)
                est = baseline_estimate.recover_point_cam(rgb, depth, K, RADIUS)
                ep_id = ep * N + n
                rec = {"episode_id": ep_id, "env": n, "step_id": step, "wanted": wants[n], **lab.as_record(), "regime_name": lab.regime.name,
                       "cam_pose_residual_mm": residual_mm, "horizon_roll_deg": _horizon_roll_deg(T_r), "n_target_px": int(tgt_mask.sum()),
                       "n_analytic_px": int(n_analytic), "footprint_ratio": float(tgt_mask.sum() / n_analytic) if n_analytic else float("nan"),
                       "n_visible_px_depth": int(n_vis_depth), "has_occluder": bool(has_o[n]),
                       "target_x_w": float(p_w[0]), "target_y_w": float(p_w[1]), "target_z_w": float(p_w[2]), "detected": est is not None,
                       **_census(rgb, depth, tgt_mask, occ_mask)}
                if est is not None:
                    err = est.point_cam - lab.point_cam
                    cosang = float(np.dot(est.point_cam, lab.point_cam) / max(np.linalg.norm(est.point_cam) * lab.range_m, 1e-12))
                    rec.update({"err_mm": float(np.linalg.norm(err) * 1e3), "range_err_mm": float((np.linalg.norm(est.point_cam) - lab.range_m) * 1e3),
                                "recover_bearing_deg": float(np.degrees(np.arccos(np.clip(cosang, -1, 1)))), "du": float(est.uv[0] - lab.uv[0]), "dv": float(est.uv[1] - lab.uv[1]),
                                "n_core_px": est.n_core_px, "core_radius_px": est.core_radius_px})
                rows.append(rec)
                frames.append({"rgb": rgb, "depth": depth, "label": lab, "T": T_r, "q": q_left_np[n], "episode_id": ep_id, "regime": lab.regime.name, "est_uv": est.uv if est is not None else None})
            tm["label"] += time.perf_counter() - tl
        print(f"  batch {ep+1:>3}/{n_ep}  frames {len(rows):>6}  postures accepted {int(accepted.sum())}/{N} in {tries.max()} rounds  worst residual {worst_residual_mm:.3f} mm"
              f"   {time.perf_counter()-t_ep:5.1f} s/batch   t {time.perf_counter()-t0:.0f}s", flush=True)
    return report(out, rows, frames, K, worst_residual_mm, skipped, episodes_skipped, roll_rejects, posture_tries, posture_yield, tm, t0)

def report(out, rows, frames, K, worst_residual_mm, skipped, episodes_skipped, roll_rejects, posture_tries, posture_yield, tm, t0):
    n = len(rows)
    if n == 0:
        print("no frames produced"); return 1
    eps = sorted({r["episode_id"] for r in rows}); roll_of = {}
    for r in rows: roll_of.setdefault(r["episode_id"], float(r["horizon_roll_deg"]))
    ood = {e for e in eps if 120.0 <= roll_of[e] < 156.0}; rest = [e for e in eps if e not in ood]
    perm = np.random.default_rng(args_cli.seed + 1).permutation(len(rest)); n_tr, n_va = int(0.8 * len(rest)), int(0.1 * len(rest))
    split_of = {rest[j]: ("train" if i < n_tr else "val" if i < n_tr + n_va else "test") for i, j in enumerate(perm)}; split_of.update({e: "ood" for e in ood})
    for r in rows: r["split"] = split_of[r["episode_id"]]
    from collections import Counter
    sc = Counter(r["split"] for r in rows); counts = Counter(r["regime_name"] for r in rows)
    print(f"\n  SPLITS (by episode; ood = settled roll in [+120,+156) deg): " + "  ".join(f"{k} {sc.get(k, 0)}" for k in ("train", "val", "test", "ood")))
    np.savez_compressed(out / "isaac_smoke.npz",
        rgb=np.stack([f["rgb"] for f in frames]), depth=np.stack([f["depth"] for f in frames]).astype(np.float16),
        point_cam_star=np.stack([f["label"].point_cam for f in frames]).astype(np.float32), uv_star=np.stack([f["label"].uv for f in frames]).astype(np.float32),
        regime=np.array([int(f["label"].regime) for f in frames], dtype=np.uint8), visible_fraction=np.array([f["label"].visible_fraction for f in frames], np.float32),
        position_weight=np.array([f["label"].position_weight for f in frames], np.float32), in_frustum=np.array([f["label"].in_frustum for f in frames], dtype=bool),
        T_world_optical=np.stack([f["T"] for f in frames]).astype(np.float32), left_q=np.stack([f["q"] for f in frames]).astype(np.float32),
        episode_id=np.array([f["episode_id"] for f in frames], dtype=np.int32), split=np.array([split_of[f["episode_id"]] for f in frames]), K=K.astype(np.float32))
    keys = sorted({k for r in rows for k in r})
    with (out / "manifest.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    if args_cli.dump_frames:
        import imageio.v3 as iio
        od = out / "overlays"; od.mkdir(exist_ok=True)
        for i, f in enumerate(frames[:args_cli.dump_frames]):
            k = 4; img = np.repeat(np.repeat(f["rgb"], k, axis=0), k, axis=1); _cross(img, f["label"].uv, k, (255, 255, 255))
            if f["est_uv"] is not None: _cross(img, f["est_uv"], k, (0, 0, 0), arm=5)
            iio.imwrite(od / f"{i:02d}_{f['regime']}_r{f['label'].range_m:.2f}m.png", img)
    det = [r for r in rows if r["detected"] and r["regime_name"] == "CLEAR"]
    st = p3gen.round_trip_stats(det) if det else {"n": 0}
    G = p3gen.GATES
    gates = {"G1_p95_3d_mm": st.get("p95_3d_mm", np.nan), "G2_med_3d_mm": st.get("med_3d_mm", np.nan), "G3_p95_bearing_deg": st.get("p95_bearing_deg", np.nan),
             "G4_p95_range_mm": st.get("p95_range_mm", np.nan), "G5_mean_du_px": st.get("mean_du_px", np.nan), "G5_mean_dv_px": st.get("mean_dv_px", np.nan)}
    pilot = json.load(open(args_cli.pilot_report)) if args_cli.pilot_report.exists() else None
    rg = np.array([r["range_m"] for r in rows]); infr = np.array([bool(r["in_frustum"]) for r in rows])
    print(f"\n  FRAMES {n} in {len(eps)} episodes ({episodes_skipped} env-episodes sat out, {skipped} draws abandoned, {roll_rejects} roll rejects)   {time.perf_counter()-t0:.0f}s")
    print(f"  regime mix   CLEAR {counts['CLEAR']/n:.4f}  PARTIAL {counts['PARTIAL']/n:.4f}  HIDDEN {counts['HIDDEN']/n:.4f}" + (f"   (pilot {pilot['regime_counts']['CLEAR']/pilot['frames']:.4f} / {pilot['regime_counts']['PARTIAL']/pilot['frames']:.4f} / {pilot['regime_counts']['HIDDEN']/pilot['frames']:.4f})" if pilot else ""))
    print(f"  range m      min {rg.min():.3f}  p10 {np.percentile(rg,10):.3f}  med {np.median(rg):.3f}  p90 {np.percentile(rg,90):.3f}  max {rg.max():.3f}   in_frustum {infr.mean():.4f}   frac > 1.20 m {np.mean(rg > 1.20):.4f}")
    cen = {k: float(np.mean([r[k] for r in rows])) for k in ("frac_finite_depth", "frac_target_px", "frac_occluder_px", "frac_structure_px", "frac_near_field_px")}
    cen["min_structure_depth_m"] = float(np.nanmedian([r["min_structure_depth_m"] for r in rows]))
    print("  census (mean over frames)" + (" vs pilot" if pilot else "") + ":")
    for k, v in cen.items():
        pv = pilot["census"]["hidden"].get(k) if pilot else None
        print(f"    {k:<24} {v:9.5f}" + (f"   pilot {pv:9.5f}   ratio {v/pv if pv else float('nan'):6.3f}" if pv is not None else ""))
    print(f"\n  GATES on CLEAR detections (n = {st.get('n', 0)}) vs STEP15 s2 bands and the LD-1 pilot:")
    print(f"    {'gate':<20} {'value':>9} {'band lo':>9} {'band hi':>9} {'hard bar':>9} {'pilot':>9}  verdict")
    verdicts = {}
    for g, v in gates.items():
        lo, hi, bar = BANDS[g]; pv = pilot["gates"][g]["value"] if pilot and g in pilot["gates"] else float("nan")
        vv = abs(v) if g.startswith("G5") else v
        in_band = lo <= v <= hi; under = (vv <= bar)
        verdict = "PASS" if in_band and under else ("INVESTIGATE (under bar, outside band)" if under else "FAIL")
        verdicts[g] = {"value": float(v), "band": [lo, hi], "bar": bar, "in_band": bool(in_band), "under_bar": bool(under), "verdict": verdict, "pilot": float(pv)}
        print(f"    {g:<20} {v:9.4f} {lo:9.4f} {hi:9.4f} {bar:9.4f} {pv:9.4f}  {verdict}")
    g6 = worst_residual_mm <= 1.0
    print(f"    {'G6_cam_pose_residual':<20} {worst_residual_mm:9.4f} {'':>9} {'':>9} {1.0:9.4f} {pilot['worst_cam_pose_residual_mm'] if pilot else float('nan'):9.4f}  {'PASS' if g6 else 'FAIL'}")
    tot = time.perf_counter() - t0; per = tot / n
    print(f"\n  COST  total {tot:.0f} s for {n} frames = {per*1000:.1f} ms/frame   split: settle {tm['settle']/n*1000:.1f}  plan {tm['plan']/n*1000:.1f}  render+readback {tm['render']/n*1000:.1f}  label {tm['label']/n*1000:.1f} ms/frame  (startup {tot-sum(tm.values()):.0f} s)")
    print(f"        -> {args_cli.extrapolate_frames} frames = {per*args_cli.extrapolate_frames/3600:.2f} h at this power cap;  GPU: {_power_cap()}")
    print(f"  POSTURES tries/env-episode median {np.median(posture_tries):.1f} max {max(posture_tries)}; placement yield median {np.median(posture_yield):.2f}")
    (out / "report.json").write_text(json.dumps({
        "frames": n, "episodes": len(eps), "num_envs": args_cli.num_envs, "seed": args_cli.seed, "seed_policy": "one rng stream per env: default_rng(SeedSequence([seed, env])); probe SeedSequence([seed, 977, env, episode]); split permutation seed+1",
        "range_envelope": args_cli.range_envelope, "deploy_range": DEPLOY_RANGE if args_cli.range_envelope == "deploy" else None,
        "principal_point": {"mode": args_cli.principal_point, "rendered": [RW, RH], "crop_origin": [CROP_X0, CROP_Y0], "cropped_cxcy": list(PP_INT), "target_cxcy": list(PP_ZED)},
        "K": K.tolist(), "skipped": skipped, "env_episodes_skipped": episodes_skipped, "roll_rejects": roll_rejects, "housing_modes": ["hidden"],
        "regime_counts": dict(counts), "splits": dict(sc), "range_m": {"min": float(rg.min()), "p10": float(np.percentile(rg, 10)), "med": float(np.median(rg)), "p90": float(np.percentile(rg, 90)), "max": float(rg.max()), "frac_gt_1p20": float(np.mean(rg > 1.20))},
        "round_trip_clear": st, "census": {"hidden": cen}, "gates": verdicts, "G6_cam_pose_residual_mm": {"value": worst_residual_mm, "bar": 1.0, "pass": bool(g6)},
        "overall_pass": bool(all(v["verdict"] == "PASS" for v in verdicts.values()) and g6),
        "cost": {"total_s": tot, "ms_per_frame": per * 1000, "split_ms_per_frame": {k: v / n * 1000 for k, v in tm.items()}, "extrapolated_h": per * args_cli.extrapolate_frames / 3600, "extrapolate_frames": args_cli.extrapolate_frames, "gpu_power": _power_cap()},
        "posture_screen": {"tries_median": float(np.median(posture_tries)), "tries_max": int(max(posture_tries)), "yield_median": float(np.median(posture_yield))},
        "pilot_report": str(args_cli.pilot_report)}, indent=2))
    print(f"\n  wrote {out}/isaac_smoke.npz, manifest.csv, report.json")
    return 0

if __name__ == "__main__":
    try:
        rc = main()
    except SystemExit as e:
        print(e); rc = 1
    except Exception:  # noqa: BLE001
        import traceback; traceback.print_exc(); rc = 1
    sys.stdout.flush()
    os._exit(rc)
