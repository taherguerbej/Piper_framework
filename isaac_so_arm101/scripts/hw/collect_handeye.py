"""H1.5 — interactive hand-eye calibration data collection (eye-in-hand, left arm).

Run on the Jetson with the system python3.10, against a running ZED wrapper
and a connected left Piper arm on can0:
    source /opt/ros/humble/setup.bash
    python3 scripts/hw/collect_handeye.py --marker-size 0.10

Controls:
    ENTER   capture a sample (rejected if: no marker detected, reprojection
            error > --reproj-max-px, or the arm moved between two joint
            reads --still-dt apart by more than --still-eps rad)
    q ENTER save handeye_samples.npz, solve AX=XB with tsai/daniilidis/park,
            print each method's T_link6_cam, their pairwise disagreement,
            and each method's deviation from BOTH priors: the analytic
            geometry.T_link6_optical() (training-time constant) and an
            independent cross-check computed by composing the dual_piper.urdf
            fixed-joint chain left_link6 -> ... -> left_zed_left_camera_frame_optical
            (see geometry.py's module docstring for the known ~2.6 cm Z gap
            between these two priors).

Robot state comes from piper_sdk directly (can0), never from ROS — this
script only ever reads joints (via piper_reader.read_joints_rad, itself
READ ONLY / guarded, see piper_reader.py's module docstring). Camera frames
come from camera_source.CameraSource (ROS topics from the existing ZED
wrapper).

--dry-run exercises the full accept/reject + solve pipeline against
synthetically rendered marker images (perception.synthetic), with no ROS,
no piper_sdk, no hardware at all — see run_dry_run() below.
"""

from __future__ import annotations

import argparse
import select
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from isaac_so_arm101.perception import calibration, detector, fk, geometry, synthetic  # noqa: E402

from piper_reader import _make_read_only, read_joints_rad  # noqa: E402

STILL_DT_S = 0.2
STILL_EPS_RAD = 1e-3
DEFAULT_REPROJ_MAX_PX = 1.0
DEFAULT_METHODS = ("tsai", "daniilidis", "park")

# left_link6 -> ... -> left_zed_left_camera_frame_optical, fixed joints only.
_ZED_CHAIN_JOINTS = (
    "left_zed_mount_joint",
    "left_zed_camera_center_joint",
    "left_zed_left_camera_joint",
    "left_zed_left_camera_joint_optical",
)


def urdf_chain_T_link6_optical(urdf_path: Path | str | None = None) -> np.ndarray:
    """Compose the URDF's fixed left_link6->...->optical chain (independent of geometry.T_link6_optical())."""
    path = urdf_path or fk._URDF_PATH
    tree = ET.parse(path)
    root = tree.getroot()
    joints_by_name = {j.get("name"): j for j in root.findall("joint")}

    T = np.eye(4)
    for name in _ZED_CHAIN_JOINTS:
        joint = joints_by_name.get(name)
        if joint is None:
            raise ValueError(f"URDF at {path} has no joint named {name!r}")
        origin = joint.find("origin")
        xyz = fk._parse_vec3(origin.get("xyz") if origin is not None else None)
        rpy = fk._parse_vec3(origin.get("rpy") if origin is not None else None)
        T_i = np.eye(4)
        T_i[:3, :3] = geometry.rpy_to_matrix(rpy)
        T_i[:3, 3] = xyz
        T = T @ T_i
    return T


def is_arm_still(piper, dt: float = STILL_DT_S, eps: float = STILL_EPS_RAD) -> tuple[bool, np.ndarray]:
    """Two joint reads `dt` apart; still iff every joint moved less than `eps` rad. Returns (still, latest_q)."""
    q0 = read_joints_rad(piper)
    time.sleep(dt)
    q1 = read_joints_rad(piper)
    still = bool(np.all(np.abs(q1 - q0) < eps))
    return still, q1


def try_capture(
    rgb: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    marker_size_m: float,
    still: bool,
    T_base_link6: np.ndarray | None,
    reproj_max_px: float = DEFAULT_REPROJ_MAX_PX,
) -> tuple[np.ndarray | None, np.ndarray | None, str | None]:
    """Hardware-independent accept/reject core, shared by the live loop and --dry-run.

    Returns (T_base_link6, T_cam_marker, reject_reason); reject_reason is
    None iff the sample was accepted.
    """
    if not still:
        return None, None, "arm moving (|delta q| >= eps between two reads 0.2s apart)"
    det = detector.detect_marker(rgb, K, dist, marker_size_m)
    if det is None:
        return None, None, "no marker detected"
    if det.reprojection_error_px > reproj_max_px:
        return None, None, f"reprojection error {det.reprojection_error_px:.3f}px > {reproj_max_px:.2f}px"
    return T_base_link6, det.T_cam_marker, None


def print_quality_report(T_base_link6_list: list[np.ndarray]) -> None:
    q = calibration.pose_set_quality(T_base_link6_list)
    status = "OK" if q["ok"] else "INSUFFICIENT"
    print(
        f"    [pose set quality: {status}] n={q['n_poses']} "
        f"max_pairwise_rot={q['max_pairwise_rotation_deg']:.1f}deg "
        f"axis_diversity={q['axis_diversity']:.3f} "
        f"translation_spread={q['translation_spread_m']:.3f}m"
    )
    for w in q["warnings"]:
        print(f"      warning: {w}")


def solve_and_report(T_base_link6_list: list[np.ndarray], T_cam_marker_list: list[np.ndarray]) -> dict:
    result = calibration.solve_hand_eye(T_base_link6_list, T_cam_marker_list, methods=DEFAULT_METHODS)
    priors = (
        ("analytic geometry.T_link6_optical()", geometry.T_link6_optical()),
        ("URDF fixed-joint chain", urdf_chain_T_link6_optical()),
    )

    print(f"\n=== hand-eye solve ({len(T_base_link6_list)} pose pairs, methods={DEFAULT_METHODS}) ===")
    for name, T in result["per_method"].items():
        pos, quat = geometry.matrix_to_pose(T)
        print(
            f"[{name}] T_link6_cam pos=({pos[0]:+.4f},{pos[1]:+.4f},{pos[2]:+.4f}) m "
            f"quat_wxyz=({quat[0]:+.4f},{quat[1]:+.4f},{quat[2]:+.4f},{quat[3]:+.4f})"
        )
        for prior_name, T_prior in priors:
            rot_err = calibration._rotation_angle_deg(T[:3, :3].T @ T_prior[:3, :3])
            pos_err_mm = float(np.linalg.norm(T[:3, 3] - T_prior[:3, 3]) * 1000.0)
            print(f"    vs {prior_name}: rot_err={rot_err:6.2f} deg  pos_err={pos_err_mm:7.2f} mm")

    print("--- pairwise cross-method disagreement ---")
    for pair, d in result["pairwise_disagreement"].items():
        print(f"[{pair}] rotation={d['rotation_deg']:.3f} deg  translation={d['translation_mm']:.3f} mm")
    return result


def run_dry_run(marker_size_m: float, reproj_max_px: float) -> None:
    """Synthetic end-to-end proof of the accept/reject + solve pipeline. No hardware, no ROS."""
    rng = np.random.default_rng(0)
    K = np.array([[700.0, 0.0, 480.0], [0.0, 700.0, 270.0], [0.0, 0.0, 1.0]])
    dist = np.zeros(5)
    image_size = (540, 960)  # matches the real ZED wrapper's working resolution

    T_link6_cam_gt = geometry.T_link6_optical()  # synthetic ground truth
    T_base_marker = geometry.pose_to_matrix((0.35, -0.05, 0.32), (1.0, 0.0, 0.0, 0.0))

    T_base_link6_list: list[np.ndarray] = []
    T_cam_marker_list: list[np.ndarray] = []
    n_target = 12
    attempts = 0
    last_rgb = None
    print(f"[dry-run] generating up to {n_target} synthetic samples ...")
    while len(T_base_link6_list) < n_target and attempts < n_target * 20:
        attempts += 1
        # Sample the camera->marker view directly (guaranteed in-frame,
        # well-conditioned — same helper perception/tests/test_estimator_e2e.py
        # uses) and back out the consistent T_base_link6, rather than sampling
        # a joint config q and hoping fk.left_base_to_link6(q) happens to point
        # the wrist camera at the fixed marker pose: this repo has no inverse
        # kinematics, and empirically that approach hits the marker on well
        # under 5% of random q draws.
        T_cam_marker_true = synthetic.sample_camera_marker_pose(rng, marker_size_m, K, image_size)
        T_base_link6 = (
            T_base_marker
            @ geometry.invert_transform(T_cam_marker_true)
            @ geometry.invert_transform(T_link6_cam_gt)
        )
        rgb, _depth = synthetic.render_marker_view(T_cam_marker_true, K, marker_size_m, image_size=image_size)
        last_rgb = rgb
        T_b, T_c, reason = try_capture(rgb, K, dist, marker_size_m, True, T_base_link6, reproj_max_px)
        if reason:
            print(f"[dry-run] attempt {attempts} rejected: {reason}")
            continue
        T_base_link6_list.append(T_b)
        T_cam_marker_list.append(T_c)
        print(f"[dry-run] accepted sample {len(T_base_link6_list)}/{n_target}")
        print_quality_report(T_base_link6_list)

    if len(T_base_link6_list) < 3:
        raise RuntimeError(f"dry-run: only accumulated {len(T_base_link6_list)} accepted samples, need >=3")

    # Exercise both rejection paths explicitly, against a real rendered frame.
    _, _, reason = try_capture(last_rgb, K, dist, marker_size_m, False, None, reproj_max_px)
    assert reason is not None and "moving" in reason, f"expected arm-moving rejection, got {reason!r}"
    print(f"[dry-run] arm-moving rejection path OK: {reason!r}")

    blank = np.full((image_size[0], image_size[1], 3), 200, dtype=np.uint8)
    _, _, reason = try_capture(blank, K, dist, marker_size_m, True, np.eye(4), reproj_max_px)
    assert reason == "no marker detected", f"expected no-marker rejection, got {reason!r}"
    print(f"[dry-run] no-marker rejection path OK: {reason!r}")

    result = solve_and_report(T_base_link6_list, T_cam_marker_list)
    print("\n[dry-run] recovered T_link6_cam vs synthetic ground truth:")
    for name, T in result["per_method"].items():
        pos_err_mm = float(np.linalg.norm(T[:3, 3] - T_link6_cam_gt[:3, 3]) * 1000.0)
        rot_err_deg = calibration._rotation_angle_deg(T[:3, :3].T @ T_link6_cam_gt[:3, :3])
        print(f"    [{name}] pos_err={pos_err_mm:.3f} mm  rot_err={rot_err_deg:.3f} deg")
        # Ceiling, not a tight bound: real corner-detection noise through actual
        # rendering (not the noiseless pure-matrix composition test_calibration.py
        # uses) has a documented few-mm noise floor at this K/resolution -- see
        # perception/tests/test_estimator_e2e.py's module docstring for the same
        # rationale applied to the PnP/depth routes.
        assert pos_err_mm < 8.0 and rot_err_deg < 1.5, f"{name} failed to recover synthetic ground truth"

    print("\n[dry-run] PASSED: accept/reject + quality-report + solve pipeline verified end-to-end, no hardware.")


def run_live(args: argparse.Namespace) -> None:
    import rclpy
    from piper_sdk import C_PiperInterface_V2

    from camera_source import CameraSource

    piper = C_PiperInterface_V2(can_name=args.can)
    piper.ConnectPort()  # read-only queries only, see piper_reader.py's module docstring
    _make_read_only(piper)

    rclpy.init()
    cam = CameraSource()
    print(f"[collect_handeye] connected: can={args.can} (READ ONLY), camera_source subscribed.")
    print("Press ENTER to capture a sample, or 'q' + ENTER to solve & quit.")

    T_base_link6_list: list[np.ndarray] = []
    T_cam_marker_list: list[np.ndarray] = []

    try:
        while True:
            rclpy.spin_once(cam, timeout_sec=0.05)
            ready, _, _ = select.select([sys.stdin], [], [], 0.0)
            if not ready:
                continue
            line = sys.stdin.readline()
            if line.strip().lower() == "q":
                break

            frame = cam.latest()
            if frame is None:
                print("  no camera frame yet (waiting for camera_info + rgb) — not captured")
                continue
            rgb, _depth, K = frame

            still, q = is_arm_still(piper)
            T_base_link6 = fk.left_base_to_link6(q) if still else None
            T_b, T_c, reason = try_capture(
                rgb, K, cam.dist, args.marker_size, still, T_base_link6, args.reproj_max_px
            )
            if reason:
                print(f"  REJECTED: {reason}")
                continue

            T_base_link6_list.append(T_b)
            T_cam_marker_list.append(T_c)
            print(f"  accepted sample {len(T_base_link6_list)}")
            print_quality_report(T_base_link6_list)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        # rclpy installs its own SIGINT handler that shuts the context down
        # directly, so Ctrl-C surfaces here as ExternalShutdownException out
        # of spin_once(), not as a Python KeyboardInterrupt (see camera_source.py).
        pass
    finally:
        if rclpy.ok():
            cam.destroy_node()
            rclpy.shutdown()

    if T_base_link6_list:
        np.savez(
            args.out,
            T_base_link6=np.array(T_base_link6_list),
            T_cam_marker=np.array(T_cam_marker_list),
        )
        print(f"\nsaved {len(T_base_link6_list)} samples to {args.out}")
    if len(T_base_link6_list) >= 3:
        solve_and_report(T_base_link6_list, T_cam_marker_list)
    else:
        print(f"need >=3 accepted samples to solve hand-eye, have {len(T_base_link6_list)} — skipping solve")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--marker-size", type=float, required=True, help="printed marker side length in meters")
    ap.add_argument("--can", default="can0")
    ap.add_argument("--out", default="handeye_samples.npz")
    ap.add_argument("--reproj-max-px", type=float, default=DEFAULT_REPROJ_MAX_PX)
    ap.add_argument("--dry-run", action="store_true", help="synthetic end-to-end test, no hardware/ROS")
    args = ap.parse_args()

    if args.dry_run:
        run_dry_run(args.marker_size, args.reproj_max_px)
        return
    run_live(args)


if __name__ == "__main__":
    main()
