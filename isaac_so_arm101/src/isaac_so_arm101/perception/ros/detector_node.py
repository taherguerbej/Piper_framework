"""STUB, UNTESTED: ROS2 node wrapping `detector.detect_marker`.

Subscribes rgb/depth/camera_info, publishes a detection message. Never
exercised against a real ROS2 graph or real topics — written to the expected
message shapes, not verified against them. Wire up + test before trusting it
on hardware.
"""

from __future__ import annotations

import numpy as np

from .. import detector

try:
    import rclpy
    from cv_bridge import CvBridge
    from geometry_msgs.msg import Point
    from rclpy.node import Node
    from sensor_msgs.msg import CameraInfo, Image
    from std_msgs.msg import Bool, Float32

    _ROS_AVAILABLE = True
except ImportError:  # pragma: no cover - no ROS2 install in this environment
    _ROS_AVAILABLE = False
    Node = object  # type: ignore[assignment,misc]


class DetectorNode(Node):
    """STUB: rgb + depth + camera_info -> marker center/corners/pose detection topic.

    Not registered as a ROS2 entry point; instantiate manually once wired
    into a launch file. Topic names/types are a best guess at the eventual
    interface, not a contract.
    """

    def __init__(self, marker_size_m: float = 0.09):
        if not _ROS_AVAILABLE:
            raise ImportError("rclpy / cv_bridge / sensor_msgs are required to run DetectorNode")
        super().__init__("perception_detector_node")
        self._bridge = CvBridge()
        self._marker_size_m = marker_size_m
        self._K: np.ndarray | None = None
        self._dist: np.ndarray | None = None

        self.create_subscription(CameraInfo, "camera_info", self._on_camera_info, 10)
        self.create_subscription(Image, "rgb", self._on_rgb, 10)

        self._detected_pub = self.create_publisher(Bool, "detection/valid", 10)
        self._center_pub = self.create_publisher(Point, "detection/center_px", 10)
        self._reproj_err_pub = self.create_publisher(Float32, "detection/reprojection_error_px", 10)

    def _on_camera_info(self, msg: "CameraInfo") -> None:
        self._K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        self._dist = np.array(msg.d, dtype=np.float64)

    def _on_rgb(self, msg: "Image") -> None:
        if self._K is None:
            return
        rgb = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        det = detector.detect_marker(rgb, self._K, self._dist, self._marker_size_m)

        self._detected_pub.publish(Bool(data=det is not None))
        if det is not None:
            u, v = det.center_px
            self._center_pub.publish(Point(x=float(u), y=float(v), z=0.0))
            self._reproj_err_pub.publish(Float32(data=det.reprojection_error_px))


def main() -> None:  # pragma: no cover
    if not _ROS_AVAILABLE:
        raise ImportError("rclpy is required to run this node")
    rclpy.init()
    node = DetectorNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":  # pragma: no cover
    main()
