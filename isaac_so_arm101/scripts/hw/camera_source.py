"""H1.2 — thin ROS2 subscriber over the existing ZED wrapper topics.

No Piper ROS integration here — camera only. Robot state comes from
piper_sdk directly (see piper_reader.py), not from ROS.

Run on the Jetson with the system python3.10 (rclpy needs ROS Humble, not
the repo .venv), against an already-running ZED wrapper:
    source /opt/ros/humble/setup.bash
    python3 scripts/hw/camera_source.py        # standalone test mode, 2 Hz

The rgb/depth pixel-conversion logic is NOT reimplemented here: it's
imported straight from perception/live_detect_test.py (`img_to_np`,
`depth_to_np`), which already does this correctly against the real ZED
wrapper's encodings (bgra8/rgba8/bgr8/rgb8 for rgb, 32FC1 for depth).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from isaac_so_arm101.perception.live_detect_test import depth_to_np, img_to_np  # noqa: E402

RGB_TOPIC = "/zed/zed_node/rgb/image_rect_color"
DEPTH_TOPIC = "/zed/zed_node/depth/depth_registered"
CAMERA_INFO_TOPIC = "/zed/zed_node/rgb/camera_info"


class CameraSource(Node):
    """Subscribes the ZED rgb/depth/camera_info topics; `.latest()` for the newest frame."""

    def __init__(self, node_name: str = "camera_source"):
        super().__init__(node_name)
        self._rgb: np.ndarray | None = None
        self._depth: np.ndarray | None = None
        self.K: np.ndarray | None = None
        self.dist: np.ndarray | None = None
        self.info_size: tuple[int, int] = (0, 0)

        self.create_subscription(CameraInfo, CAMERA_INFO_TOPIC, self._on_info, 10)
        self.create_subscription(Image, RGB_TOPIC, self._on_rgb, 10)
        self.create_subscription(Image, DEPTH_TOPIC, self._on_depth, 10)

    def _on_info(self, msg: CameraInfo) -> None:
        if self.K is None:
            self.K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
            self.dist = np.array(msg.d, dtype=np.float64) if len(msg.d) else np.zeros(5)
            self.info_size = (msg.width, msg.height)
            self.get_logger().info(f"camera_info received: {msg.width}x{msg.height}\nK=\n{self.K}")

    def _on_rgb(self, msg: Image) -> None:
        try:
            self._rgb = img_to_np(msg)
        except Exception:
            self.get_logger().error(f"rgb conversion failed: encoding={msg.encoding}")

    def _on_depth(self, msg: Image) -> None:
        try:
            self._depth = depth_to_np(msg)
        except Exception:
            self.get_logger().error(f"depth conversion failed: encoding={msg.encoding}")

    def latest(self) -> tuple[np.ndarray, np.ndarray | None, np.ndarray] | None:
        """(rgb_bgr, depth_m, K), or None if camera_info/rgb haven't arrived yet.

        `depth_m` may be None if depth hasn't arrived yet even though rgb/K have.
        """
        if self.K is None or self._rgb is None:
            return None
        return self._rgb, self._depth, self.K


def main() -> None:
    rclpy.init()
    node = CameraSource()
    print(f"[camera_source] subscribed:\n  rgb:   {RGB_TOPIC}\n  depth: {DEPTH_TOPIC}\n  info:  {CAMERA_INFO_TOPIC}")
    try:
        next_print = 0.0
        while True:
            rclpy.spin_once(node, timeout_sec=0.05)
            now = time.monotonic()
            if now >= next_print:
                next_print = now + 0.5  # 2 Hz
                frame = node.latest()
                if frame is None:
                    print("[camera_source] waiting for camera_info + rgb ...")
                    continue
                rgb, depth, K = frame
                h, w = rgb.shape[:2]
                center_depth = "n/a (no depth yet)"
                if depth is not None:
                    v, u = h // 2, w // 2
                    z = float(depth[v, u])
                    center_depth = f"{z:.3f} m" if np.isfinite(z) and z > 0 else f"invalid ({z})"
                print(f"[camera_source] rgb={w}x{h} K=\n{K}\ncenter depth = {center_depth}")
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        # rclpy installs its own SIGINT handler that shuts the context down
        # directly, so Ctrl-C surfaces here as ExternalShutdownException out
        # of spin_once(), not as a Python KeyboardInterrupt.
        pass
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == "__main__":
    main()
