"""P0.5 §10.2 — render throughput AT THE INTENDED ENV COUNT.

The accuracy sweep mounts six ``Camera`` prims on one env so every resolution sees a
byte-identical frame. That design is right for accuracy and *wrong* for timing: one
``sim.render()`` drives every render product on the stage, so a per-camera number
measured there is the cost of all six together. It also uses ``num_envs = 1``, and
single-env render cost does not extrapolate — tiling amortises differently.

This script therefore measures the thing P1 will actually pay for: a single
``TiledCamera`` at ``DualPiperVisionEnvCfg``'s own ``num_envs = 16``
(``dual_piper_vision_env_cfg.py:229``), with the same annotators, the same mount and
the same fixed FOV, one resolution per process.

The ONLY thing that varies between invocations is ``--res``. Focal length, aperture,
mount, annotators, scene, lighting and env count are identical.

    for r in 98x70 154x112 224x168 308x224 448x322 518x294; do
      env -u PYTHONPATH .venv/bin/python -u p05_results/p05_throughput.py \
          --headless --res $r --out p05_results/p05_throughput.csv
    done

Appends one row per invocation so the six runs accumulate into one table.

WHAT IS AND IS NOT MEASURED
---------------------------
Measured: RTX render + annotator readback for 16 envs, warm, steady state; and the
same with the physics step included, which is what a data-collection loop pays per
frame batch.

NOT measured: the DINOv2 backbone. That cost is not in the renderer at all. It scales
with PATCH-TOKEN COUNT — attention O(n^2), MLP O(n) — so the patch count is carried in
the output as the first-order estimate and is reported separately, never folded into
the render number.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import statistics
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--res", type=str, required=True, metavar="WxH",
                    help="The ONE resolution this process measures. One per process: "
                         "sim.render() drives every render product on the stage at once, "
                         "so two cameras in one process cannot be timed apart.")
parser.add_argument("--num-envs", type=int, default=16,
                    help="Intended training env count. Default 16 == "
                         "DualPiperVisionEnvCfg.scene.num_envs, the count P1 would collect at.")
parser.add_argument("--warmup", type=int, default=20,
                    help="Renders discarded before timing, so shader compilation and the "
                         "first-frame allocation do not land in the measurement.")
parser.add_argument("--iters", type=int, default=60, help="Timed iterations.")
parser.add_argument("--out", type=str, default="p05_results/p05_throughput.csv")
parser.add_argument("--antialiasing", choices=["Off", "FXAA", "TAA", "DLSS", "DLAA"],
                    default="Off",
                    help="Held at Off to match the accuracy sweep. DLSS would render "
                         "internally at ~58%% of the requested size, so the timing would "
                         "not be the timing of the resolution under study.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import TiledCamera, TiledCameraCfg  # noqa: E402
from isaaclab.sim import RenderCfg, SimulationCfg, SimulationContext  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402
from pxr import UsdGeom  # noqa: E402

sys.path.insert(0, "src")
from isaac_so_arm101.robots.dual_piper import DUAL_PIPER_CFG  # noqa: E402
from isaac_so_arm101.training.dual_piper_vision_env_cfg import (  # noqa: E402
    CAMERA_CLIPPING_RANGE,
    CAMERA_HORIZONTAL_APERTURE,
    URDF_OPTICAL_OFFSET_POS,
    URDF_OPTICAL_OFFSET_QUAT,
    _focal_length_for_half_fov,
)

HALF_FOV_DEG = 55.0
FOCAL_LENGTH = _focal_length_for_half_fov(HALF_FOV_DEG, CAMERA_HORIZONTAL_APERTURE)
DEPTH_ANNOTATOR = "distance_to_image_plane"
PATCH = 14
AA_SETTING = "/rtx/post/aa/op"
AA_MAP = {"off": 0, "taa": 1, "fxaa": 2, "dlss": 3, "dlaa": 4}

W, H = (int(x) for x in args_cli.res.lower().split("x"))


@configclass
class SceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0),
    )
    robot = DUAL_PIPER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    wrist_cam = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/left_link6/wrist_cam",
        update_period=0.0,
        width=W,
        height=H,
        data_types=["rgb", DEPTH_ANNOTATOR],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=FOCAL_LENGTH,
            horizontal_aperture=CAMERA_HORIZONTAL_APERTURE,
            clipping_range=CAMERA_CLIPPING_RANGE,
        ),
        offset=TiledCameraCfg.OffsetCfg(
            pos=URDF_OPTICAL_OFFSET_POS,
            rot=URDF_OPTICAL_OFFSET_QUAT,
            convention="ros",
        ),
    )


def force_aa(mode: str) -> int:
    """Same read-back assertion as the accuracy sweep: SimulationContext swallows a
    failed AA change in a bare ``except Exception: pass``, and a silent fallback to DLSS
    would mean timing a different resolution than the one requested."""
    import carb
    import omni.replicator.core as rep

    rep.settings.set_render_rtx_realtime(antialiasing=mode)
    got = carb.settings.get_settings().get(AA_SETTING)
    if got != AA_MAP[mode.lower()]:
        raise SystemExit(f"ABORT: antialiasing did not take ({AA_SETTING} = {got!r}).")
    return got


def main() -> None:
    sim = SimulationContext(SimulationCfg(
        dt=1.0 / 60.0, device=args_cli.device,
        render=RenderCfg(antialiasing_mode=args_cli.antialiasing)))
    aa = force_aa(args_cli.antialiasing)
    scene = InteractiveScene(SceneCfg(num_envs=args_cli.num_envs, env_spacing=4.0))

    # The lens frame sits inside the ZED housing box; hiding it is render-only and must
    # precede sim.reset(). Kept here so the rendered workload matches the sweep's.
    for i in range(args_cli.num_envs):
        p = sim.stage.GetPrimAtPath(
            f"/World/envs/env_{i}/Robot/left_zed_camera_center/visuals")
        if p.IsValid():
            UsdGeom.Imageable(p).MakeInvisible()

    sim.reset()
    cam: TiledCamera = scene["wrist_cam"]
    robot = scene["robot"]
    q0 = robot.data.default_joint_pos.clone()
    robot.write_joint_state_to_sim(q0, torch.zeros_like(q0))
    dt = sim.get_physics_dt()

    for _ in range(args_cli.warmup):
        sim.step()
        scene.update(dt)
        sim.render()
        cam.update(dt, force_recompute=True)

    render_ms, step_render_ms = [], []
    for _ in range(args_cli.iters):
        t0 = time.perf_counter()
        sim.render()
        cam.update(dt, force_recompute=True)
        render_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        robot.set_joint_position_target(q0)
        robot.write_data_to_sim()
        scene.write_data_to_sim()
        sim.step()
        scene.update(dt)
        sim.render()
        cam.update(dt, force_recompute=True)
        step_render_ms.append((time.perf_counter() - t0) * 1000.0)

    # Sanity: the buffers really are the requested size. A silent DLSS fallback or a
    # clamped tile would otherwise be timed as if it were the requested resolution.
    got_rgb = tuple(cam.data.output["rgb"].shape)
    got_depth = tuple(cam.data.output[DEPTH_ANNOTATOR].shape)
    if got_rgb[1:3] != (H, W):
        raise SystemExit(f"ABORT: rgb buffer is {got_rgb}, expected (*, {H}, {W}, *).")

    r_med = statistics.median(render_ms)
    sr_med = statistics.median(step_render_ms)
    n = args_cli.num_envs
    # One "frame" = one env's image. A render batch produces `num_envs` of them.
    fps_render = n / (r_med / 1000.0)
    fps_loop = n / (sr_med / 1000.0)
    # rgb uint8 x3 + depth float16 (what a dataset writer would sensibly store)
    bytes_per_frame = W * H * 3 + W * H * 2
    gb_per_100k = bytes_per_frame * 100_000 / 1024 ** 3
    n_patch = (W // PATCH) * (H // PATCH)

    print("=" * 100)
    print(f"P0.5 §10.2 THROUGHPUT — {W}x{H} @ num_envs={n} (TiledCamera, AA={args_cli.antialiasing}, "
          f"{AA_SETTING}={aa})")
    print("=" * 100)
    print(f"  patch grid ................. {W//PATCH}x{H//PATCH} = {n_patch} tokens")
    print(f"  render+readback ............ {r_med:8.2f} ms/batch  (p10 "
          f"{statistics.quantiles(render_ms, n=10)[0]:.2f}, p90 "
          f"{statistics.quantiles(render_ms, n=10)[-1]:.2f})")
    print(f"  step+render+readback ....... {sr_med:8.2f} ms/batch")
    print(f"  images/s (render only) ..... {fps_render:8.1f}   -> {fps_render*3600/1000:.1f} k frames/hour")
    print(f"  images/s (collection loop) . {fps_loop:8.1f}   -> {fps_loop*3600/1000:.1f} k frames/hour")
    print(f"  hours for 100 k frames ..... {100_000/fps_loop/3600:8.2f}")
    print(f"  storage per 100 k frames ... {gb_per_100k:8.2f} GB  "
          f"(rgb uint8 + depth float16, uncompressed)")

    row = {
        "resolution": f"{W}x{H}", "width": W, "height": H,
        "patch_grid": f"{W//PATCH}x{H//PATCH}", "n_patch_tokens": n_patch,
        "num_envs": n, "antialiasing": args_cli.antialiasing,
        "iters": args_cli.iters,
        "render_ms_median": round(r_med, 4),
        "render_ms_p90": round(statistics.quantiles(render_ms, n=10)[-1], 4),
        "step_render_ms_median": round(sr_med, 4),
        "images_per_s_render": round(fps_render, 3),
        "images_per_s_loop": round(fps_loop, 3),
        "kframes_per_hour_loop": round(fps_loop * 3600 / 1000, 3),
        "hours_per_100k_frames": round(100_000 / fps_loop / 3600, 4),
        "gb_per_100k_frames": round(gb_per_100k, 4),
        "rgb_shape": str(got_rgb), "depth_shape": str(got_depth),
    }
    exists = os.path.exists(args_cli.out)
    with open(args_cli.out, "a", newline="") as fh:
        wri = csv.DictWriter(fh, fieldnames=list(row))
        if not exists:
            wri.writeheader()
        wri.writerow(row)
    print(f"\n  appended -> {args_cli.out}")


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
