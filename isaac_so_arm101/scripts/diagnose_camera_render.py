#!/usr/bin/env python3
"""Render a physical-URDF ZED camera diagnostic; it does not alter v3.

Usage on an RTX-enabled Isaac Sim host:
    .venv/bin/python -u scripts/diagnose_camera_render.py --headless

The diagnostic reuses the existing camera-only vision scene solely for its
physics-free, command-synchronised target sphere.  Its camera offset is
recomposed from ``dual_piper.urdf`` rather than from the frozen teacher frame.
"""

from __future__ import annotations

import argparse
import math
import sys
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path

import torch

from isaaclab.app import AppLauncher


print("[M2 DEBUG] entering script", flush=True)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = Path("/mnt/user-data/outputs")
EXPECTED_OUTPUT_FILES = (
    "camera_target_center.png",
    "camera_target_off_axis.png",
    "camera_target_out_of_view.png",
    "camera_depth_center.png",
)
EXIT_CHECK_FAILED = 1
EXIT_RTX_UNAVAILABLE = 3
EXIT_CAMERA_INITIALIZATION_FAILED = 4

parser = argparse.ArgumentParser(description="Render the physical URDF ZED optical frame.")
parser.add_argument("--num-envs", type=int, default=1)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
print("[M2 DEBUG] AppLauncher created", flush=True)
simulation_app = app_launcher.app
print("[M2 DEBUG] Isaac Sim initialized", flush=True)

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import isaac_so_arm101.tasks  # noqa: F401, E402 -- registers repo tasks
import isaac_so_arm101.training  # noqa: F401, E402 -- registers diagnostic scene
from isaaclab.utils import math as math_utils  # noqa: E402
from isaac_so_arm101.perception import geometry  # noqa: E402
from isaac_so_arm101.training.dual_piper_vision_env_cfg import (  # noqa: E402
    CAMERA_HORIZONTAL_APERTURE,
    TARGET_MARKER_RADIUS,
)
from isaaclab_tasks.utils import load_cfg_from_registry  # noqa: E402

print("[M2 DEBUG] diagnostic imports complete", flush=True)


VISION_TASK = "Isaac-Dual-Piper-Reach-Vision-v0"
URDF_PATH = REPO_ROOT / "src/isaac_so_arm101/robots/dual_piper/dual_piper.urdf"
START_LINK = "left_link6"
CAMERA_WIDTH, CAMERA_HEIGHT = 112, 84
HALF_FOV_DEG = 55.0


def print_status(name: str, passed: bool, detail: str = "") -> None:
    result = "PASS" if passed else "FAIL"
    print(f"  [{result}] {name}{': ' + detail if detail else ''}", flush=True)


def looks_like_rtx_unavailable(error: Exception) -> bool:
    """Recognize renderer startup failures that leave no usable RTX device."""
    text = str(error).lower()
    return any(token in text for token in ("cuda-capable device", "no usable cuda", "rtx device", "gpu device"))


def urdf_physical_zed_optical_transform() -> tuple[np.ndarray, tuple[str, ...]]:
    """Compose the checked-in fixed URDF path to the left ZED optical link."""
    root = ET.parse(URDF_PATH).getroot()
    child_to_joint: dict[str, ET.Element] = {}
    for joint in root.findall("joint"):
        child = joint.find("child")
        if child is not None and child.get("link"):
            child_to_joint[child.get("link")] = joint

    candidates = sorted(
        link for link in child_to_joint
        if link.startswith("left_zed_") and "left_camera" in link and link.endswith("_optical")
    )
    if len(candidates) != 1:
        raise ValueError(f"expected exactly one left ZED optical link, found {candidates}")

    chain: list[ET.Element] = []
    current = candidates[0]
    while current != START_LINK:
        joint = child_to_joint.get(current)
        if joint is None or joint.get("type") != "fixed":
            raise ValueError(f"cannot form fixed chain from {START_LINK} to {candidates[0]}")
        parent = joint.find("parent")
        if parent is None or parent.get("link") is None:
            raise ValueError(f"joint {joint.get('name')} has no parent link")
        chain.append(joint)
        current = parent.get("link")

    T = np.eye(4)
    ordered_chain = tuple(reversed(chain))
    for joint in ordered_chain:
        origin = joint.find("origin")
        xyz = tuple(float(v) for v in (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split())
        rpy = tuple(float(v) for v in (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split())
        T_joint = np.eye(4)
        T_joint[:3, :3] = geometry.rpy_to_matrix(rpy)
        T_joint[:3, 3] = xyz
        T = T @ T_joint
    return T, tuple(joint.get("name", "<unnamed>") for joint in ordered_chain)


def save_rgb(path: Path, rgb: np.ndarray) -> None:
    Image.fromarray(rgb[..., :3].astype(np.uint8)).save(path)


def save_depth(path: Path, depth: np.ndarray) -> None:
    """Save finite perpendicular depth as a visible grayscale image."""
    finite = np.isfinite(depth) & (depth > 0)
    image = np.zeros(depth.shape, dtype=np.uint8)
    if finite.any():
        lo, hi = float(depth[finite].min()), float(depth[finite].max())
        image[finite] = (255 * (1 - np.clip((depth[finite] - lo) / max(hi - lo, 1e-6), 0, 1))).astype(np.uint8)
    Image.fromarray(image).save(path)


def set_target_from_camera_frame(env, camera_point: torch.Tensor) -> None:
    """Put the command (and therefore the marker) at ``camera_point`` in ROS camera coordinates."""
    camera = env.scene["wrist_cam"]
    robot = env.scene["robot"]
    target_w = camera.data.pos_w + math_utils.quat_apply(camera.data.quat_w_ros, camera_point)
    identity = torch.zeros_like(camera.data.quat_w_ros)
    identity[:, 0] = 1.0
    target_b, target_q_b = math_utils.subtract_frame_transforms(
        robot.data.root_pos_w, robot.data.root_quat_w, target_w, identity
    )
    # This is a diagnostic command injection. DualPiperVisionEnv synchronizes
    # target_marker from this exact command immediately before each render.
    env.command_manager.get_term("right_ee_pose").command[:] = torch.cat((target_b, target_q_b), dim=-1)


def render_case(env, name: str, requested_camera_point: tuple[float, float, float]) -> dict[str, object]:
    device = env.device
    p_req = torch.tensor(requested_camera_point, device=device, dtype=torch.float32).repeat(env.num_envs, 1)
    set_target_from_camera_frame(env, p_req)
    # The first step synchronizes and renders the command-driven marker. The
    # second makes the RTX output available on all supported Isaac Lab builds.
    action = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=device)
    env.step(action)
    env.step(action)

    camera = env.scene["wrist_cam"]
    target_w = env.target_marker_pose_w[:, :3]
    p_cam = math_utils.quat_rotate_inverse(camera.data.quat_w_ros, target_w - camera.data.pos_w)
    K = camera.data.intrinsic_matrices[0]
    x, y, z = (float(v) for v in p_cam[0])
    u = float(K[0, 0] * x / z + K[0, 2]) if z > 0 else float("nan")
    v = float(K[1, 1] * y / z + K[1, 2]) if z > 0 else float("nan")
    depth = camera.data.output["distance_to_image_plane"][0, ..., 0].cpu().numpy()
    rgb = camera.data.output["rgb"][0].cpu().numpy()
    ui, vi = int(round(u)), int(round(v)) if np.isfinite(v) else -1
    in_frame = z > 0 and 0 <= ui < CAMERA_WIDTH and 0 <= vi < CAMERA_HEIGHT
    measured = float(depth[vi, ui]) if in_frame else float("nan")
    print(
        f"{name}: target camera frame = [{x:+.5f}, {y:+.5f}, {z:+.5f}] m; "
        f"pixel = ({u:.2f}, {v:.2f}); in_frame={in_frame}; depth={measured:.5f} m",
        flush=True,
    )
    return {"rgb": rgb, "depth": depth, "p_cam": (x, y, z), "pixel": (u, v), "in_frame": in_frame, "depth_at_pixel": measured}


def main() -> int:
    print("[M2 DEBUG] entering diagnostic main", flush=True)
    # This check is deliberately AFTER AppLauncher. Isaac Sim's selected
    # rendering experience must be allowed to initialize before CUDA state is
    # evaluated; there is no CPU rendering fallback for this RTX diagnostic.
    if not torch.cuda.is_available():
        print("RUNTIME VERIFICATION BLOCKED: Isaac Sim RTX device unavailable", flush=True)
        return EXIT_RTX_UNAVAILABLE
    DEFAULT_OUT_DIR.mkdir(parents=True, exist_ok=True)
    T_urdf, chain = urdf_physical_zed_optical_transform()
    position, quat = geometry.matrix_to_pose(T_urdf)
    focal_length = (0.5 * CAMERA_HORIZONTAL_APERTURE) / math.tan(math.radians(HALF_FOV_DEG))
    computed_half_fov = math.degrees(math.atan(CAMERA_HORIZONTAL_APERTURE / (2.0 * focal_length)))

    print("=== Physical ZED Camera Render Diagnostic ===")
    print(f"URDF fixed joints: {' -> '.join(chain)}")
    print(f"physical offset position (m): {np.array2string(position, precision=8)}")
    print(f"physical offset quaternion (wxyz): {np.array2string(quat, precision=8)}")
    print("camera convention: ros (+Z forward, +X right, +Y down)")
    print(f"resolution: {CAMERA_WIDTH} x {CAMERA_HEIGHT}")
    print(f"focal length / aperture: {focal_length:.6f} cm / {CAMERA_HORIZONTAL_APERTURE:.6f} cm")
    print(f"computed horizontal half-FOV: {computed_half_fov:.6f} deg")
    print("expected output files:")
    for filename in EXPECTED_OUTPUT_FILES:
        print(f"  {DEFAULT_OUT_DIR / filename}")

    cfg = load_cfg_from_registry(VISION_TASK, "env_cfg_entry_point")
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device or cfg.sim.device
    cfg.commands.right_ee_pose.debug_vis = False
    cfg.scene.wrist_cam.width = CAMERA_WIDTH
    cfg.scene.wrist_cam.height = CAMERA_HEIGHT
    cfg.scene.wrist_cam.offset.pos = tuple(float(v) for v in position)
    cfg.scene.wrist_cam.offset.rot = tuple(float(v) for v in quat)
    cfg.scene.wrist_cam.offset.convention = "ros"
    cfg.scene.wrist_cam.spawn.focal_length = focal_length
    cfg.scene.wrist_cam.spawn.horizontal_aperture = CAMERA_HORIZONTAL_APERTURE

    print("[M2 DEBUG] scene construction begins", flush=True)
    try:
        env = gym.make(VISION_TASK, cfg=cfg)
    except Exception as error:
        if looks_like_rtx_unavailable(error):
            print("RUNTIME VERIFICATION BLOCKED: Isaac Sim RTX device unavailable", flush=True)
            return EXIT_RTX_UNAVAILABLE
        traceback.print_exc()
        print(f"RUNTIME VERIFICATION FAILED: camera initialization error: {error}", flush=True)
        return EXIT_CAMERA_INITIALIZATION_FAILED
    print("[M2 DEBUG] scene construction complete", flush=True)
    unwrapped = env.unwrapped
    try:
        env.reset()
        camera = unwrapped.scene["wrist_cam"]
        K = camera.data.intrinsic_matrices[0].cpu().numpy()
        camera_initialized = (
            {"rgb", "distance_to_image_plane"}.issubset(camera.data.output)
            and np.isfinite(K).all()
            and K[0, 0] > 0
            and K[1, 1] > 0
        )
        runtime_half_fov = math.degrees(math.atan(CAMERA_WIDTH / (2.0 * K[0, 0])))
        print(f"runtime intrinsics: fx={K[0,0]:.5f}, fy={K[1,1]:.5f}, cx={K[0,2]:.5f}, cy={K[1,2]:.5f}")
        print(f"runtime horizontal half-FOV: {runtime_half_fov:.6f} deg")

        # ROS optical coordinates: +X shifts right in pixels, +Y shifts down.
        cases = {
            "center": (0.0, 0.0, 0.45),
            "left": (-0.14, 0.0, 0.45),
            "right": (0.14, 0.0, 0.45),
            "above": (0.0, -0.10, 0.45),
            "below": (0.0, 0.10, 0.45),
            "off_axis": (0.14, -0.10, 0.45),
            "out_of_view": (0.95, 0.0, 0.45),
        }
        results = {name: render_case(unwrapped, name, point) for name, point in cases.items()}
        save_rgb(DEFAULT_OUT_DIR / "camera_target_center.png", results["center"]["rgb"])
        save_rgb(DEFAULT_OUT_DIR / "camera_target_off_axis.png", results["off_axis"]["rgb"])
        save_rgb(DEFAULT_OUT_DIR / "camera_target_out_of_view.png", results["out_of_view"]["rgb"])
        save_depth(DEFAULT_OUT_DIR / "camera_depth_center.png", results["center"]["depth"])

        x, y, true_z = results["center"]["p_cam"]
        measured = results["center"]["depth_at_pixel"]
        raw_error = abs(measured - true_z)
        surface_error = abs(measured - (true_z - TARGET_MARKER_RADIUS))
        print("\nDepth sanity (centre case):")
        print(f"  true_z (sphere centre): {true_z:.6f} m")
        print(f"  measured_depth: {measured:.6f} m")
        print(f"  absolute_error to centre: {raw_error:.6f} m")
        print(f"  absolute_error to near sphere surface: {surface_error:.6f} m")
        print("  (the centre pixel intersects the sphere surface, one radius before its centre)")

        centre_u, centre_v = results["center"]["pixel"]
        centre_ok = results["center"]["in_frame"] and abs(centre_u - K[0, 2]) < 3 and abs(centre_v - K[1, 2]) < 3
        axes_ok = (
            results["right"]["pixel"][0] > results["left"]["pixel"][0]
            and results["below"]["pixel"][1] > results["above"]["pixel"][1]
        )
        out_ok = not results["out_of_view"]["in_frame"]
        depth_ok = surface_error < 0.005
        fov_ok = abs(runtime_half_fov - HALF_FOV_DEG) < 0.5
        files_ok = all((DEFAULT_OUT_DIR / filename).is_file() for filename in EXPECTED_OUTPUT_FILES)
        print("\n=== Runtime Verification Summary ===")
        print_status("camera initialization", camera_initialized, "RGB + distance_to_image_plane available")
        print_status("target centered in image", centre_ok)
        print_status("off-axis projection", axes_ok, "+X right, +Y down")
        print_status("outside-FOV visibility", out_ok, "target projects outside the image")
        print_status("55 deg horizontal half-FOV", fov_ok, f"runtime={runtime_half_fov:.6f} deg")
        print_status("depth_to_target consistency", depth_ok, f"surface error={surface_error * 1000.0:.3f} mm")
        print_status("expected PNGs written", files_ok, str(DEFAULT_OUT_DIR))
        passed = camera_initialized and centre_ok and axes_ok and out_ok and fov_ok and depth_ok and files_ok
        print(f"RESULT: {'PASS' if passed else 'FAIL'}")
        return 0 if passed else EXIT_CHECK_FAILED
    finally:
        env.close()


if __name__ == "__main__":
    print("[M2 DEBUG] invoking diagnostic main", flush=True)
    exit_code = EXIT_CAMERA_INITIALIZATION_FAILED
    try:
        exit_code = main()
    finally:
        print("[M2 DEBUG] shutting down Isaac Sim", flush=True)
        simulation_app.close()
    raise SystemExit(exit_code)
