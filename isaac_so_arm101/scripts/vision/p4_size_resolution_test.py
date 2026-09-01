#!/usr/bin/env python3
"""TEST 4 — does target SIZE behave the way HANDOFF §4.1 predicts, on the REAL renderer?

Two claims under test, and the second is the load-bearing one:

  4a  "smaller is worse on BOTH terms"  -- the weak corollary. §4.1 predicts a 5 cm sphere
      at 0.5 m scores 1.89 mm bearing / 0.64 mm range / 2.00 mm total, and a 3 cm sphere
      2.68 / 1.10 / 2.89. The RANGE half is counterintuitive and is what needs checking:
      it only worsens because the core radius hits its 1.0 px floor, so rho is IDENTICAL
      across sizes and a smaller sphere presents more curvature over the same disk. If
      `n_core` is not pinned at the floor in the render, the prediction is not applicable
      and a divergence cannot be attributed. **`n_core` is therefore logged per frame.**

  4b  "sphere size and resolution are THE SAME KNOB" -- the equivalence. Footprint depends
      on (R/Z)*f_px, so a 3 cm sphere at 154x112 should behave like a 5 cm sphere at
      92x67 (154*0.6 = 92.4, 112*0.6 = 67.2). Run this script at both resolutions and
      compare those two cells. One comparison validates the whole size<->resolution frame.

DESIGN CONSTRAINTS, each learned the hard way and each stated at its site:

  * PAIRED, not two independent samples. Placement variance dominates the error
    distribution; P3.5 needed n=86/301 for its gates. Here BOTH sizes are rendered at the
    SAME placement, so the size difference is a within-pair contrast and tens of
    placements suffice. This is P3.5 run 1's housing-A/B pattern.
  * A SPAWNED USD SPHERE'S RADIUS IS BAKED AT SPAWN -- p3_isaac_replication deviation #2,
    which is why its occluder radius was fixed. So TWO sphere prims are spawned and one is
    PARKED underground while the other is placed. They are both red, so having both in
    frame at once would give the single-blob detector two blobs.
  * Q_PIN is the SETTLED joint state, never the commanded pose. Re-writing the command
    each frame teleports the arm back to its un-sagged pose: 41.289 mm of camera jump,
    measured 2026-08-30, caught by G6.
  * The wrist camera sits at world z ~ 0.19 m, so downward postures put placements
    UNDERGROUND. Ground clearance is screened per placement.
  * The ZED housing is HIDDEN (P3.5 §7): the URDF puts the optical frame inside the
    housing solid, and leaving it visible collapses the regime mix to 78% HIDDEN.

Writes ONE CSV of per-frame rows. No dataset, no npz, no training, no config touched.

Run::

    env -u PYTHONPATH .venv/bin/python -u scripts/vision/p4_size_resolution_test.py \
        --res 154x112 --placements 30 --headless --out p4_size_154x112.csv
    env -u PYTHONPATH .venv/bin/python -u scripts/vision/p4_size_resolution_test.py \
        --res 92x67 --placements 30 --headless --out p4_size_92x67.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--res", type=str, default="154x112", metavar="WxH")
parser.add_argument("--placements", type=int, default=30,
                    help="Placements PER DISTANCE. Each is rendered at BOTH sphere sizes.")
parser.add_argument("--distances", type=str, default="0.30,0.50",
                    help="Comma-separated Z in metres. §4.1's table says both sizes are "
                         "comfortably detectable at 0.30 and 0.50 m.")
parser.add_argument("--diameters", type=str, default="0.05,0.03")
parser.add_argument("--seed", type=int, default=20260831)
parser.add_argument("--out", type=str, required=True)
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

from isaac_so_arm101.perception import (  # noqa: E402
    baseline_estimate,
    geometry,
    labels,
    synthetic,
)
from isaac_so_arm101.robots.dual_piper import DUAL_PIPER_CFG  # noqa: E402
from isaac_so_arm101.training.dual_piper_vision_env_cfg import (  # noqa: E402
    CAMERA_HORIZONTAL_APERTURE,
    TARGET_MARKER_COLOR,
    URDF_OPTICAL_OFFSET_POS,
    URDF_OPTICAL_OFFSET_QUAT,
    _focal_length_for_half_fov,
)

ENV_NS = "/World/envs/env_0"
ROBOT_PATH = f"{ENV_NS}/Robot"
LINK6_PATH = f"{ROBOT_PATH}/left_link6"
CAM_PATH = f"{LINK6_PATH}/p4_size_cam"
HOUSING_PRIM = f"{ROBOT_PATH}/left_zed_camera_center/visuals"

W, H = (int(v) for v in args_cli.res.lower().split("x"))
HALF_FOV_DEG = labels.HALF_FOV_DEG
FOCAL_LENGTH = _focal_length_for_half_fov(HALF_FOV_DEG, CAMERA_HORIZONTAL_APERTURE)
DEPTH_ANNOTATOR = "distance_to_image_plane"
CLIP_RANGE = (0.01, 20.0)
SETTLE_STEPS, SETTLE_TAIL_STEPS, SETTLE_TOL_MM = 180, 50, 0.02

DIAMS = [float(v) for v in args_cli.diameters.split(",")]
RADII = [d / 2 for d in DIAMS]
DISTANCES = [float(v) for v in args_cli.distances.split(",")]
KEYS = [f"S{i}" for i in range(len(RADII))]


@configclass
class SizeSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path="/World/light",
                         spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0))
    robot = DUAL_PIPER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


scene_cfg = SizeSceneCfg(num_envs=1, env_spacing=4.0)
for key, R in zip(KEYS, RADII):
    setattr(scene_cfg, key, RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{key}",
        spawn=sim_utils.SphereCfg(
            radius=R,
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=tuple(float(v) for v in TARGET_MARKER_COLOR),
                metallic=0.0, roughness=0.9),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True, disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=1e-4),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -50.0)),
    ))


def spawn_camera() -> Camera:
    q_ros = torch.tensor([tuple(float(v) for v in URDF_OPTICAL_OFFSET_QUAT)], dtype=torch.float64)
    q_gl = math_utils.convert_camera_frame_orientation_convention(
        q_ros, origin="ros", target="opengl")[0]
    cfg = sim_utils.PinholeCameraCfg(
        focal_length=FOCAL_LENGTH, horizontal_aperture=CAMERA_HORIZONTAL_APERTURE,
        vertical_aperture=CAMERA_HORIZONTAL_APERTURE * H / W, clipping_range=CLIP_RANGE)
    cfg.func(CAM_PATH, cfg, translation=tuple(float(v) for v in URDF_OPTICAL_OFFSET_POS),
             orientation=tuple(float(v) for v in q_gl))
    return Camera(cfg=CameraCfg(
        prim_path=CAM_PATH, update_period=0.0, width=W, height=H,
        data_types=["rgb", DEPTH_ANNOTATOR], update_latest_camera_pose=True, spawn=None,
        offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0),
                                   convention="ros")))


def main() -> int:
    sim = SimulationContext(SimulationCfg(dt=1.0 / 60.0, device=args_cli.device,
                                          render=RenderCfg(antialiasing_mode="Off")))
    scene = InteractiveScene(scene_cfg)
    stage = sim.stage

    print("=" * 78)
    print(f"TEST 4 — size x resolution on the REAL renderer.  {W}x{H}")
    print("=" * 78, flush=True)

    prim = stage.GetPrimAtPath(HOUSING_PRIM)
    if prim.IsValid():
        UsdGeom.Imageable(prim).MakeInvisible()
        print(f"  ZED housing HIDDEN: {HOUSING_PRIM}")
    else:
        print(f"  WARNING: {HOUSING_PRIM} not found — housing NOT hidden")
    cam = spawn_camera()

    sim.reset()
    robot = scene["robot"]
    bid = robot.body_names.index("left_link6")
    dev = robot.data.body_pos_w.device
    off_p = torch.tensor([tuple(float(v) for v in URDF_OPTICAL_OFFSET_POS)],
                         device=dev, dtype=torch.float32)
    off_q = torch.tensor([tuple(float(v) for v in URDF_OPTICAL_OFFSET_QUAT)],
                         device=dev, dtype=torch.float32)

    def _frames_now():
        lp, lq = robot.data.body_pos_w[:, bid, :], robot.data.body_quat_w[:, bid, :]
        cp, cq = math_utils.combine_frame_transforms(lp, lq, off_p, off_q)
        return (cp[0].double().cpu().numpy(),
                math_utils.matrix_from_quat(cq)[0].double().cpu().numpy())

    def _T_now():
        p, R = _frames_now()
        T = np.eye(4); T[:3, :3], T[:3, 3] = R, p
        return T

    def _phys_step(q):
        robot.set_joint_position_target(q); robot.write_data_to_sim()
        scene.write_data_to_sim(); sim.step(); scene.update(sim.get_physics_dt())

    def _put(asset, p_w):
        st = asset.data.default_root_state.clone()
        st[:, 0:3] = torch.tensor(np.asarray(p_w, dtype=np.float64),
                                  device=st.device, dtype=st.dtype)
        st[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=st.device, dtype=st.dtype)
        st[:, 7:] = 0.0
        asset.write_root_state_to_sim(st)

    PARKED = np.array([0.0, 0.0, -50.0])

    def _grab(q_pin):
        robot.write_joint_state_to_sim(q_pin, torch.zeros_like(q_pin))
        scene.write_data_to_sim(); sim.step(); scene.update(sim.get_physics_dt())
        for _ in range(3):
            sim.render(); cam.update(sim.get_physics_dt(), force_recompute=True)
        sim.render(); cam.update(sim.get_physics_dt(), force_recompute=True)
        rgb = cam.data.output["rgb"][0, ..., :3].detach().cpu().numpy().astype(np.uint8)
        depth = np.squeeze(
            cam.data.output[DEPTH_ANNOTATOR][0].detach().cpu().numpy()).astype(np.float32)
        return rgb, depth, cam.data.intrinsic_matrices[0].double().cpu().numpy()

    # ---------------------------------------------------------------- settle once
    q_home = robot.data.default_joint_pos.clone()
    robot.write_joint_state_to_sim(q_home, torch.zeros_like(q_home))
    for _ in range(12):
        _phys_step(q_home)
    p12 = _frames_now()[0]; prev, steps = p12, []
    for _ in range(SETTLE_STEPS - 12):
        _phys_step(q_home)
        now = _frames_now()[0]
        steps.append(1000.0 * float(np.linalg.norm(now - prev))); prev = now
    tail = max(steps[-SETTLE_TAIL_STEPS:])
    print(f"  SETTLE tail {tail:.5f} mm/step (tol {SETTLE_TOL_MM})  "
          f"step12->conv {1000.0 * float(np.linalg.norm(prev - p12)):.3f} mm")
    if tail > SETTLE_TOL_MM:
        raise SystemExit("ABORT: arm still moving — the P0.5 defect.")

    Q_PIN = robot.data.joint_pos.clone()
    _, _, K = _grab(Q_PIN)
    K_expect = labels.default_intrinsics(width=W, height=H)
    dK = float(np.abs(K - K_expect).max())
    print(f"  LIVE INTRINSICS fx {K[0,0]:.4f} (expect {K_expect[0,0]:.4f})  "
          f"cx,cy {K[0,2]:.2f},{K[1,2]:.2f}  max|dK| {dK:.5f}")
    if dK > 0.05:
        raise SystemExit(f"ABORT: live K disagrees by {dK:.4f}")

    objs = [scene[k] for k in KEYS]
    for o in objs:
        _put(o, PARKED)

    rng = np.random.default_rng(args_cli.seed)
    tan_h = math.tan(math.radians(HALF_FOV_DEG))
    tan_v = (0.5 * H) / K[1, 1]
    rows, skipped = [], 0
    T = _T_now()

    for Z in DISTANCES:
        made = 0
        while made < args_cli.placements:
            # lateral spread inside the frustum, with a margin so the limb is not clipped
            p_cam = np.array([rng.uniform(-0.55, 0.55) * tan_h * Z,
                              rng.uniform(-0.55, 0.55) * tan_v * Z, Z])
            p_w = geometry.transform_point(T, p_cam)
            if p_w[2] <= max(RADII) + 0.02:      # the underground screen
                skipped += 1
                continue
            made += 1
            # THE PAIRING: identical p_w, one size at a time, the other parked.
            for key, R, obj in zip(KEYS, RADII, objs):
                for other in objs:
                    _put(other, PARKED)
                _put(obj, p_w)
                rgb, depth, _ = _grab(Q_PIN)
                T_render = _T_now()                       # recompose AFTER the step
                p_true = geometry.transform_point(geometry.invert_transform(T_render), p_w)
                lab = labels.make_label(p_w, T_render, K, 1.0)
                det = baseline_estimate.detect_red_blob(rgb, depth, strict=False)
                est = baseline_estimate.recover_point_cam(rgb, depth, K, R)
                n_analytic = synthetic._footprint_px(
                    synthetic.Sphere(p_true, R), K, H, W, 512) if p_true[2] > 0 else 0
                rec = {
                    "res": f"{W}x{H}", "fx": round(float(K[0, 0]), 4),
                    "diam_cm": round(2 * R * 100, 1), "radius_m": R, "Z_planned": Z,
                    "range_m": float(lab.range_m), "bearing_deg": float(lab.bearing_deg),
                    "u_star": float(lab.uv[0]), "v_star": float(lab.uv[1]),
                    "n_analytic_px": int(n_analytic),
                    "n_mask_px": int(det.area_px) if det else 0,
                    "detected": det is not None and est is not None,
                }
                if est is not None:
                    err = est.point_cam - p_true
                    cosang = float(np.dot(est.point_cam, p_true) / max(
                        np.linalg.norm(est.point_cam) * np.linalg.norm(p_true), 1e-12))
                    rec.update({
                        "err_mm": 1000.0 * float(np.linalg.norm(err)),
                        "range_err_mm": 1000.0 * float(
                            np.linalg.norm(est.point_cam) - np.linalg.norm(p_true)),
                        "recover_bearing_deg": math.degrees(
                            math.acos(float(np.clip(cosang, -1, 1)))),
                        "n_core_px": int(est.n_core_px),
                        "core_radius_px": float(est.core_radius_px),
                        "core_at_floor": bool(abs(est.core_radius_px - 1.0) < 1e-9),
                    })
                else:
                    rec.update({k: float("nan") for k in
                                ("err_mm", "range_err_mm", "recover_bearing_deg")})
                    rec.update({"n_core_px": 0, "core_radius_px": float("nan"),
                                "core_at_floor": False})
                rows.append(rec)
        print(f"  Z={Z:.2f} m  done ({made} placements x {len(RADII)} sizes)", flush=True)

    out = Path(args_cli.out)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    print(f"\n  underground placements rejected: {skipped}")
    print(f"  WROTE {out}  ({len(rows)} rows)")
    print("\n" + "=" * 78)
    print(f"{'res':>9} {'diam':>6} {'Z':>6} {'n':>4} {'det%':>6} {'n_mask':>7} {'n_core':>7} "
          f"{'core@floor':>11} {'bearing_mm':>11} {'range_mm':>10} {'total_mm':>9}")
    print("=" * 78)
    for Z in DISTANCES:
        for R in RADII:
            sel = [r for r in rows if r["radius_m"] == R and r["Z_planned"] == Z]
            det = [r for r in sel if r["detected"]]
            if not det:
                print(f"{W}x{H:>4} {2*R*100:>5.0f}cm {Z:>5.2f}m {len(sel):>4} "
                      f"{0.0:>5.1f}% —  NOT DETECTED")
                continue
            med = lambda k: float(np.median([r[k] for r in det]))  # noqa: E731
            # bearing term in mm at this range, and the range term, decomposed the way
            # §4.1's model states them
            b_mm = float(np.median([math.radians(r["recover_bearing_deg"]) * r["range_m"] * 1000
                                    for r in det]))
            print(f"{W}x{H:>4} {2*R*100:>5.0f}cm {Z:>5.2f}m {len(sel):>4} "
                  f"{100*len(det)/len(sel):>5.1f}% {med('n_mask_px'):>7.1f} "
                  f"{med('n_core_px'):>7.1f} "
                  f"{100*sum(r['core_at_floor'] for r in det)/len(det):>10.0f}% "
                  f"{b_mm:>11.2f} {abs(med('range_err_mm')):>10.2f} {med('err_mm'):>9.2f}")
    return 0


try:
    rc = main()
except Exception:
    import traceback
    traceback.print_exc()
    rc = 1
finally:
    sys.stdout.flush()
    os._exit(rc if isinstance(rc, int) else 1)
