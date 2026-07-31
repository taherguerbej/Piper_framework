"""Live ArUco detection test — perception package vs real ZED X.

Run on the laptop with the system python3.10 (rclpy needs ROS Humble, not the .venv):
    export ROS_DOMAIN_ID=0
    source /opt/ros/humble/setup.bash
    python3 src/isaac_so_arm101/perception/live_detect_test.py --marker-size 0.10

Prints detection rate, center pixel, PnP distance, and depth-route distance.
Hold a printed ArUco (DICT_4X4_50, id 0, measured side length in meters via
--marker-size) in front of the camera and compare printed distance to a tape measure.
"""

import argparse
import sys
import traceback
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

# perception package (no ROS inside it — we bridge here); anchor on this
# file's location so the script works from any cwd.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from isaac_so_arm101.perception import detector, geometry  # noqa: E402


def img_to_np(msg: Image) -> np.ndarray:
    arr = np.frombuffer(msg.data, dtype=np.uint8)
    if msg.encoding in ("bgra8", "rgba8"):
        img = arr.reshape(msg.height, msg.width, 4)[:, :, :3]
    elif msg.encoding in ("bgr8", "rgb8"):
        img = arr.reshape(msg.height, msg.width, 3)
    else:
        raise ValueError(f"unexpected encoding {msg.encoding}")
    if msg.encoding.startswith("rgb"):
        img = img[:, :, ::-1].copy()  # detector expects BGR (OpenCV)
    return img


def depth_to_np(msg: Image) -> np.ndarray:
    if msg.encoding != "32FC1":
        raise ValueError(f"unexpected depth encoding {msg.encoding}")
    return np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width)


class LiveDetectTest(Node):
    def __init__(self, marker_size: float):
        super().__init__("live_detect_test")
        self.marker_size = marker_size
        self.K = None
        self.dist = None
        self.depth = None
        self.info_size = (0, 0)
        self.n_frames = 0
        self.n_detected = 0
        self.create_subscription(
            CameraInfo, "/zed/zed_node/rgb/camera_info", self.on_info, 10)
        self.create_subscription(
            Image, "/zed/zed_node/rgb/image_rect_color", self.on_rgb, 10)
        self.create_subscription(
            Image, "/zed/zed_node/depth/depth_registered", self.on_depth, 10)

    def on_info(self, msg):
        if self.K is None:
            self.K = np.array(msg.k).reshape(3, 3)
            self.dist = np.array(msg.d) if len(msg.d) else np.zeros(5)
            self.info_size = (msg.width, msg.height)
            self.get_logger().info(
                f"camera_info received: {msg.width}x{msg.height}\nK=\n{self.K}")

    def on_depth(self, msg):
        self.depth = depth_to_np(msg)

    def on_rgb(self, msg):
        # a live test must not die on one bad frame
        try:
            self._process_rgb(msg)
        except Exception:
            self.get_logger().error(f"frame processing failed:\n{traceback.format_exc()}")

    def _process_rgb(self, msg):
        if self.K is None:
            return
        self.n_frames += 1
        img = img_to_np(msg)
        det = detector.detect_marker(img, self.K, self.dist, self.marker_size)
        if det is None:
            if self.n_frames % 10 == 0:
                rate = self.n_detected / self.n_frames
                self.get_logger().info(f"no marker | detection rate {rate:.2f}")
            return
        self.n_detected += 1
        # route b: PnP distance
        t_pnp = det.T_cam_marker[:3, 3]
        d_pnp = float(np.linalg.norm(t_pnp))
        # route a: depth at center pixel; any failure here (no depth yet, NaN,
        # out-of-bounds, shape mismatch) degrades to d_depth=nan, never a crash
        d_depth = float("nan")
        depth = self.depth  # snapshot in case on_depth swaps it mid-frame
        try:
            if depth is not None:
                u, v = int(round(det.center_px[0])), int(round(det.center_px[1]))
                if 0 <= v < depth.shape[0] and 0 <= u < depth.shape[1]:
                    z = float(depth[v, u])
                    if np.isfinite(z) and z > 0:
                        p_depth = geometry.backproject(det.center_px, z, self.K)
                        d_depth = float(np.linalg.norm(p_depth))
        except Exception:
            self.get_logger().warning(f"depth route failed:\n{traceback.format_exc()}")
        # intrinsics debug: does camera_info fx describe the pixels we receive?
        # implied_fx = side_px * Z / marker_size, with Z from the depth route when
        # available (depth barely depends on fx), else the tape-measured 0.736 m.
        sides = np.linalg.norm(det.corners_px - np.roll(det.corners_px, -1, axis=0), axis=1)
        side_px = float(sides.mean())
        z_ref = d_depth if np.isfinite(d_depth) and d_depth > 0 else 0.736
        if np.isfinite(side_px) and self.marker_size > 0:
            implied_fx = side_px * z_ref / self.marker_size
        else:
            implied_fx = float("nan")
        self.get_logger().info(
            f"[intrinsics] image={msg.width}x{msg.height} "
            f"camera_info={self.info_size[0]}x{self.info_size[1]} | "
            f"marker side={side_px:.1f}px | implied_fx={implied_fx:.1f} "
            f"(Z={z_ref:.3f} m) vs camera_info fx={self.K[0, 0]:.2f}"
        )
        rate = self.n_detected / self.n_frames
        diff_cm = abs(d_pnp - d_depth) * 100 if np.isfinite(d_depth) else float("nan")
        self.get_logger().info(
            f"id={det.marker_id} center=({det.center_px[0]:.0f},{det.center_px[1]:.0f}) "
            f"PnP dist={d_pnp:.3f} m | depth dist={d_depth:.3f} m | "
            f"routes diff={diff_cm:.1f} cm | "
            f"reproj={det.reprojection_error_px:.2f}px | det rate={rate:.2f}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--marker-size", type=float, required=True,
                    help="printed marker side length in meters (measure it!)")
    args = ap.parse_args()
    rclpy.init()
    node = LiveDetectTest(args.marker_size)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    rclpy.shutdown()


if __name__ == "__main__":
    main()
