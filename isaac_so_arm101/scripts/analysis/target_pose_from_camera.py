"""Recover a target's position IN THE ROBOT'S OWN FRAME from the wrist camera alone.

This is the capability the whole camera stack exists to deliver, and the one thing
`static_depth_test.py` never does: that script proves the camera *sees* correctly (pixels
and depth land where predicted), but it only ever works in the optical frame. The arm
cannot reach for a number expressed in the camera's frame.

The chain measured here is the deployed one, end to end::

    rendered RGB+depth
      -> detect the target in the image        (colour mask -> centroid)
      -> read depth at that centroid           (median over the blob)
      -> geometry.backproject(uv, z, K)        -> point in the OPTICAL frame
      -> + radius along the ray                -> the sphere CENTRE, not its near surface
      -> T_link6_optical()                     -> point in LINK6's frame
      -> link6 pose from PhysX                 -> point in WORLD
      -> robot root pose                       -> point in the ROBOT BASE frame
      -> compare against ground truth

`geometry.backproject` and `geometry.T_link6_optical` are the same functions the runtime
estimator uses, so this exercises the deployed code path rather than a bespoke derivation.

WHAT THIS PROVES, AND WHAT IT DOES NOT
--------------------------------------
It proves the back-projection and the transform chain are arithmetically right, and that
the depth/pixel measurements are good enough to hit a few mm at working distance.

It does NOT prove the mount is correct. The transform used to RENDER and the transform
used to RECOVER are the same constant, so the loop closes for any mount — the same
self-consistency limit `static_depth_test.py --place-mount` exists to expose. On hardware
the mount is the unknown; that is hand-eye's job. Budget accordingly: this chain
contributes single-digit mm, an unmeasured mount can contribute tens.

Run::

    .venv/bin/python -u scripts/analysis/target_pose_from_camera.py
    .venv/bin/python -u scripts/analysis/target_pose_from_camera.py --no-window
    .venv/bin/python -u scripts/analysis/target_pose_from_camera.py --mount preflip

Scope: reads DUAL_PIPER_CFG, changes nothing on disk, touches no training constant.
"""

from __future__ import annotations

import argparse
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--mount", choices=["urdf", "preflip"], default="urdf",
                    help="link6->optical transform to mount the camera with.")
parser.add_argument("--cam-width", type=int, default=320)
parser.add_argument("--cam-height", type=int, default=240)
parser.add_argument("--no-window", action="store_true", help="measurements only, no live view.")
parser.add_argument("--duration", type=float, default=120.0, help="live-view seconds (0 = until 'q').")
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
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from pxr import UsdGeom  # noqa: E402

sys.path.insert(0, "src")
from isaac_so_arm101.perception import geometry  # noqa: E402
from isaac_so_arm101.robots.dual_piper import DUAL_PIPER_CFG  # noqa: E402

ENV_NS = "/World/envs/env_0"
ROBOT_PATH = f"{ENV_NS}/Robot"
LINK6_PATH = f"{ROBOT_PATH}/left_link6"
CAMERA_PATH = f"{LINK6_PATH}/wrist_cam"
HOUSING_LINK = "left_zed_camera_center"

# Same literals as static_depth_test.py, deliberately duplicated rather than imported:
# that module launches the app at import time, so it cannot be imported.
MOUNTS = {
    "urdf": ((-0.08374, 0.001113, 0.035), (0.92388, 0.0, 0.0, -0.382683)),
    "preflip": ((-0.079498, 0.005355, 0.061), (0.653282, -0.653282, 0.270597, -0.270597)),
}
OFFSET_POS, OFFSET_QUAT = MOUNTS[args_cli.mount]

FOCAL_LENGTH = 7.34
HORIZONTAL_APERTURE = 20.955
VERTICAL_APERTURE = HORIZONTAL_APERTURE * args_cli.cam_height / args_cli.cam_width
RADIUS = 0.03

# Targets, in the OPTICAL frame (+Z forward, +X right, +Y down). All in front of the lens:
# this script is about recovering targets, so the behind-camera control sphere is omitted.
TARGETS = [
    ("S1", "red", (1.0, 0.0, 0.0), (0.00, 0.00, 0.40)),
    ("S2", "green", (0.0, 1.0, 0.0), (0.15, -0.12, 0.60)),
    ("S3", "blue", (0.0, 0.0, 1.0), (-0.15, -0.12, 0.80)),
    ("S4", "yellow", (1.0, 1.0, 0.0), (0.30, 0.12, 0.60)),
    ("S5", "magenta", (1.0, 0.0, 1.0), (-0.30, 0.12, 0.60)),
]


@configclass
class SceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0),
    )
    robot = DUAL_PIPER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


scene_cfg = SceneCfg(num_envs=1, env_spacing=4.0)
for _key, _label, _colour, _p in TARGETS:
    setattr(scene_cfg, _key, RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{_key}",
        spawn=sim_utils.SphereCfg(
            radius=RADIUS,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=_colour, metallic=0.0, roughness=0.9),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=1e-4),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -50.0)),
    ))

WRIST_CAM_CFG = CameraCfg(
    prim_path=CAMERA_PATH, update_period=0.0,
    width=args_cli.cam_width, height=args_cli.cam_height,
    data_types=["rgb", "distance_to_image_plane"],
    update_latest_camera_pose=True, spawn=None,
    offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="ros"),
)


def hide_zed_housing(stage) -> None:
    """Hide the ZED housing visual: the lens frame sits inside it. Must precede sim.reset()."""
    path = f"{ROBOT_PATH}/{HOUSING_LINK}/visuals"
    prim = stage.GetPrimAtPath(path)
    if prim.IsValid():
        UsdGeom.Imageable(prim).MakeInvisible()
        print(f"  hidden  {path}")


def spawn_wrist_camera() -> None:
    """Plain USD Camera prim under link6, mount written directly onto its transform."""
    q_ros = torch.tensor([OFFSET_QUAT], dtype=torch.float64)
    q_gl = math_utils.convert_camera_frame_orientation_convention(q_ros, origin="ros", target="opengl")[0]
    cfg = sim_utils.PinholeCameraCfg(
        focal_length=FOCAL_LENGTH, horizontal_aperture=HORIZONTAL_APERTURE,
        vertical_aperture=VERTICAL_APERTURE, clipping_range=(0.01, 20.0),
    )
    cfg.func(CAMERA_PATH, cfg, translation=tuple(float(v) for v in OFFSET_POS),
             orientation=tuple(float(v) for v in q_gl))


def detect_targets(rgb: np.ndarray, depth: np.ndarray) -> list[dict]:
    """Find the coloured targets in the image. Returns one dict per detection.

    Colour, not "nearest blob": the arm's OWN GRIPPER is the closest thing in a wrist-cam
    frame (0.05-0.15 m, bottom-right), so a pure nearest-depth search locks onto the
    gripper every time. A real target detector keys off the target's signature, and the
    saturated sphere colours stand out cleanly from the grey robot and the dome background.
    """
    r, g, b = (rgb[..., i].astype(np.int16) for i in range(3))
    hi, lo, margin = 110, 90, 40
    masks = {
        "red": (r > hi) & (g < lo) & (b < lo),
        "green": (g > hi) & (r < lo) & (b < lo),
        "blue": (b > hi) & (r < lo) & (g < lo),
        "yellow": (r > hi) & (g > hi) & (b < lo),
        "magenta": (r > hi) & (b > hi) & (g < lo),
    }
    # Require the dominant channel to actually dominate, or anti-aliased edges bleed.
    masks["red"] &= (r - np.maximum(g, b)) > margin
    masks["green"] &= (g - np.maximum(r, b)) > margin
    masks["blue"] &= (b - np.maximum(r, g)) > margin

    out = []
    finite = np.isfinite(depth) & (depth > 0)
    for label, m in masks.items():
        m = m & finite
        n = int(m.sum())
        if n < 8:
            continue
        vs, us = np.nonzero(m)
        out.append({
            "label": label,
            # +0.5: np.nonzero gives integer pixel INDICES; projections use cx = W/2, i.e.
            # pixel i spans [i, i+1) with centre i+0.5. See HANDOFF_P2_closeout_2026-08-30.md §1.
            "uv": (float(us.mean()) + 0.5, float(vs.mean()) + 0.5),
            "depth": float(np.median(depth[m])),   # median: robust to edge pixels
            "area": n,
        })
    return sorted(out, key=lambda d: d["depth"])


def recover_base_frame(uv, depth_m, K, T_base_optical) -> np.ndarray:
    """Pixel + depth -> point in the robot BASE frame, via the deployed geometry helpers."""
    p_surface = geometry.backproject(uv, depth_m, K)
    # Depth returns the NEAR SURFACE of the sphere; the centre is one radius further along
    # the same ray. Skipping this biases every estimate toward the camera by 30 mm.
    p_centre = p_surface + RADIUS * (p_surface / np.linalg.norm(p_surface))
    return geometry.transform_point(T_base_optical, p_centre)


def main() -> None:
    sim = SimulationContext(SimulationCfg(dt=1.0 / 60.0, device=args_cli.device))
    scene = InteractiveScene(scene_cfg)
    stage = sim.stage

    print("=" * 78)
    print("TARGET POSE FROM CAMERA — recovered in the ROBOT BASE frame")
    print("=" * 78)
    hide_zed_housing(stage)
    spawn_wrist_camera()
    print(f"  mount --mount {args_cli.mount}  pos {OFFSET_POS}  quat {OFFSET_QUAT}")

    cam = Camera(cfg=WRIST_CAM_CFG)
    sim.reset()
    robot = scene["robot"]

    q0 = robot.data.default_joint_pos.clone()
    robot.write_joint_state_to_sim(q0, torch.zeros_like(q0))
    for _ in range(12):
        robot.set_joint_position_target(q0)
        robot.write_data_to_sim()
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())
    sim.render()
    cam.update(sim.get_physics_dt(), force_recompute=True)

    # --- the one composition, from PhysX (never Camera.data.pos_w, which is stale) ---
    bid = robot.body_names.index("left_link6")
    link_p, link_q = robot.data.body_pos_w[:, bid, :], robot.data.body_quat_w[:, bid, :]
    off_p = torch.tensor([OFFSET_POS], device=link_p.device, dtype=link_p.dtype)
    off_q = torch.tensor([OFFSET_QUAT], device=link_p.device, dtype=link_p.dtype)
    cam_p_t, cam_q_t = math_utils.combine_frame_transforms(link_p, link_q, off_p, off_q)
    CAM_P = cam_p_t[0].double().cpu().numpy()
    R_OPT = math_utils.matrix_from_quat(cam_q_t)[0].double().cpu().numpy()
    T_world_optical = np.eye(4)
    T_world_optical[:3, :3], T_world_optical[:3, 3] = R_OPT, CAM_P

    # The robot base. Read, not assumed: DUAL_PIPER_CFG happens to put it at the world
    # origin, but that is a config detail and a scene with env offsets would break it.
    base_p = robot.data.root_pos_w[0].double().cpu().numpy()
    base_q = robot.data.root_quat_w[0].double().cpu().numpy()
    T_world_base = geometry.pose_to_matrix(base_p, base_q)
    T_base_optical = geometry.compose_transforms(geometry.invert_transform(T_world_base), T_world_optical)
    print(f"  robot base (world)   pos {np.round(base_p, 6)}  quat {np.round(base_q, 6)}")
    print(f"  optical    (world)   pos {np.round(CAM_P, 6)}")

    # --- place the targets, and remember the ground truth in the BASE frame ---
    truth_base = {}
    for key, label, _c, p_opt in TARGETS:
        p_w = CAM_P + R_OPT @ np.array(p_opt, dtype=np.float64)
        obj = scene[key]
        st = obj.data.default_root_state.clone()
        st[:, 0:3] = torch.tensor(p_w, device=st.device, dtype=st.dtype)
        st[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=st.device, dtype=st.dtype)
        st[:, 7:] = 0.0
        obj.write_root_state_to_sim(st)
        truth_base[label] = geometry.transform_point(geometry.invert_transform(T_world_base), p_w)
    scene.write_data_to_sim()
    sim.step()
    scene.update(sim.get_physics_dt())

    sim.render()
    cam.update(sim.get_physics_dt(), force_recompute=True)
    rgb = cam.data.output["rgb"][0, ..., :3].detach().cpu().numpy().astype(np.uint8)
    depth = np.squeeze(cam.data.output["distance_to_image_plane"][0].detach().cpu().numpy()).astype(np.float32)
    K = cam.data.intrinsic_matrices[0].double().cpu().numpy()
    print(f"  intrinsics  fx {K[0,0]:.4f}  fy {K[1,1]:.4f}  cx {K[0,2]:.1f}  cy {K[1,2]:.1f}")

    dets = detect_targets(rgb, depth)
    if not dets:
        print("\n** no targets detected — nothing to recover")
        return

    print("\n" + "=" * 78)
    print("RECOVERED TARGET POSITIONS (robot base frame)")
    print("=" * 78)
    print(f"{'target':9s} {'depth':>7s} {'recovered xyz (m)':^30s} {'ground truth (m)':^30s} {'err':>8s}")
    errs = []
    for d in dets:
        p = recover_base_frame(d["uv"], d["depth"], K, T_base_optical)
        t = truth_base[d["label"]]
        e_mm = float(np.linalg.norm(p - t) * 1000.0)
        errs.append((d["label"], e_mm))
        print(f"{d['label']:9s} {d['depth']:6.3f}m "
              f"[{p[0]:8.5f} {p[1]:9.5f} {p[2]:8.5f}] "
              f"[{t[0]:8.5f} {t[1]:9.5f} {t[2]:8.5f}] {e_mm:7.2f}mm")

    nearest = dets[0]
    p = recover_base_frame(nearest["uv"], nearest["depth"], K, T_base_optical)
    t = truth_base[nearest["label"]]
    print("\n" + "-" * 78)
    print(f"NEAREST TARGET: {nearest['label']} at {nearest['depth']:.4f} m "
          f"({nearest['area']} px, centroid {nearest['uv'][0]:.2f},{nearest['uv'][1]:.2f})")
    print(f"  recovered (base frame): x={p[0]:+.5f}  y={p[1]:+.5f}  z={p[2]:+.5f}  m")
    print(f"  ground truth          : x={t[0]:+.5f}  y={t[1]:+.5f}  z={t[2]:+.5f}  m")
    print(f"  error                 : {np.linalg.norm(p-t)*1000:.2f} mm "
          f"(per-axis {np.abs(p-t)*1000} mm)")
    mean_e = float(np.mean([e for _, e in errs]))
    worst = max(errs, key=lambda x: x[1])
    print(f"\n  all {len(errs)} detected: mean {mean_e:.2f} mm, worst {worst[1]:.2f} mm ({worst[0]})")
    print("  NOTE: render and recovery share one mount constant, so this bounds the "
          "back-projection\n  and transform chain — NOT the mount. See the module docstring.")

    if args_cli.no_window:
        return
    live_view(cam, sim, K, T_base_optical, truth_base)


def live_view(cam, sim, K, T_base_optical, truth_base) -> None:
    """RGB with each detection annotated by its recovered BASE-frame coordinates."""
    import matplotlib
    matplotlib.use("TkAgg", force=True)
    import matplotlib.pyplot as plt

    plt.ion()
    fig, ax = plt.subplots(figsize=(7, 5.5))
    fig.canvas.manager.set_window_title("target pose from camera — base frame")
    im = ax.imshow(np.zeros((args_cli.cam_height, args_cli.cam_width, 3), np.uint8))
    ax.set_xticks([]); ax.set_yticks([])
    state = {"stop": False}
    fig.canvas.mpl_connect("key_press_event", lambda e: state.update(stop=e.key in ("q", "escape")))
    fig.canvas.mpl_connect("close_event", lambda _e: state.update(stop=True))

    print("\nLIVE VIEW — press 'q' in the window to stop.", flush=True)
    t0 = time.time()
    while simulation_app.is_running() and not state["stop"]:
        if args_cli.duration > 0 and time.time() - t0 > args_cli.duration:
            print("duration reached")
            break
        sim.render()
        cam.update(sim.get_physics_dt(), force_recompute=True)
        rgb = cam.data.output["rgb"][0, ..., :3].detach().cpu().numpy().astype(np.uint8)
        depth = np.squeeze(cam.data.output["distance_to_image_plane"][0].detach().cpu().numpy()).astype(np.float32)
        im.set_data(rgb)
        for t in list(ax.texts):
            t.remove()
        for ln in list(ax.lines):
            ln.remove()
        dets = detect_targets(rgb, depth)
        for i, d in enumerate(dets):
            p = recover_base_frame(d["uv"], d["depth"], K, T_base_optical)
            e = np.linalg.norm(p - truth_base[d["label"]]) * 1000
            u, v = d["uv"]
            ax.plot(u, v, marker="+", markersize=10, markeredgewidth=1.5, color=d["label"], linestyle="none")
            tag = "  <-- NEAREST" if i == 0 else ""
            ax.annotate(f"{d['label']} [{p[0]:.3f},{p[1]:.3f},{p[2]:.3f}] {e:.1f}mm{tag}",
                        (u, v), textcoords="offset points", xytext=(7, 5), fontsize=6.5,
                        color=d["label"])
        ax.set_title("recovered base-frame xyz per target (nearest first)", fontsize=9)
        fig.canvas.draw_idle(); fig.canvas.flush_events()
        plt.pause(0.05)
    plt.close(fig)


try:
    main()
except Exception:
    import traceback
    traceback.print_exc()
finally:
    simulation_app.close()
