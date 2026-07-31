"""STUB, UNTESTED: ROS2 node wrapping `estimator.TargetEstimator`.

Subscribes rgb/depth/camera_info/joint_states, publishes
`/target_estimate` (PointStamped), `/target_estimate_valid` (Bool), and
`/target_estimate_staleness` (Int32). Never exercised against a real ROS2
graph — written to the expected message shapes, not verified against them.
Wire up + test before trusting it on hardware.
"""

from __future__ import annotations

import numpy as np

from ..estimator import TargetEstimator

try:
    import rclpy
    from cv_bridge import CvBridge
    from geometry_msgs.msg import PointStamped
    from message_filters import ApproximateTimeSynchronizer, Subscriber
    from rclpy.node import Node
    from sensor_msgs.msg import CameraInfo, Image, JointState
    from std_msgs.msg import Bool, Int32

    _ROS_AVAILABLE = True
except ImportError:  # pragma: no cover - no ROS2 install in this environment
    _ROS_AVAILABLE = False
    Node = object  # type: ignore[assignment,misc]

LEFT_JOINT_NAMES = [f"left_joint{i}" for i in range(1, 7)]


class EstimatorNode(Node):
    """STUB: rgb + depth + camera_info + joint_states -> /target_estimate (left-arm base frame).

    Not registered as a ROS2 entry point; instantiate manually once wired
    into a launch file. Topic names/types are a best guess at the eventual
    interface, not a contract. Depth is expected in meters (32FC1); convert
    upstream if the driver publishes 16UC1 millimeters.
    """

    def __init__(self, marker_size_m: float = 0.09, base_frame_id: str = "left_base_link"):
        if not _ROS_AVAILABLE:
            raise ImportError("rclpy / cv_bridge / message_filters / sensor_msgs are required to run EstimatorNode")
        super().__init__("perception_estimator_node")
        self._bridge = CvBridge()
        self._base_frame_id = base_frame_id
        self._estimator: TargetEstimator | None = None
        self._marker_size_m = marker_size_m
        self._latest_joint_pos: np.ndarray | None = None

        self.create_subscription(CameraInfo, "camera_info", self._on_camera_info, 10)
        self.create_subscription(JointState, "joint_states", self._on_joint_state, 10)

        rgb_sub = Subscriber(self, Image, "rgb")
        depth_sub = Subscriber(self, Image, "depth")
        self._sync = ApproximateTimeSynchronizer([rgb_sub, depth_sub], queue_size=10, slop=0.05)
        self._sync.registerCallback(self._on_rgb_depth)

        self._estimate_pub = self.create_publisher(PointStamped, "target_estimate", 10)
        self._valid_pub = self.create_publisher(Bool, "target_estimate_valid", 10)
        self._staleness_pub = self.create_publisher(Int32, "target_estimate_staleness", 10)

    def _on_camera_info(self, msg: "CameraInfo") -> None:
        if self._estimator is not None:
            return
        K = np.array(msg.k, dtype=np.float64).reshape(3, 3)
        dist = np.array(msg.d, dtype=np.float64)
        self._estimator = TargetEstimator(K=K, dist=dist, marker_size_m=self._marker_size_m)

    def _on_joint_state(self, msg: "JointState") -> None:
        name_to_pos = dict(zip(msg.name, msg.position))
        if not all(name in name_to_pos for name in LEFT_JOINT_NAMES):
            return
        self._latest_joint_pos = np.array([name_to_pos[name] for name in LEFT_JOINT_NAMES])

    def _on_rgb_depth(self, rgb_msg: "Image", depth_msg: "Image") -> None:
        if self._estimator is None or self._latest_joint_pos is None:
            return
        rgb = self._bridge.imgmsg_to_cv2(rgb_msg, desired_encoding="bgr8")
        depth = self._bridge.imgmsg_to_cv2(depth_msg, desired_encoding="32FC1")

        est = self._estimator.update(rgb, depth, self._latest_joint_pos)

        stamp = rgb_msg.header.stamp
        point_msg = PointStamped()
        point_msg.header.stamp = stamp
        point_msg.header.frame_id = self._base_frame_id
        point_msg.point.x, point_msg.point.y, point_msg.point.z = (float(v) for v in est.point_base)
        self._estimate_pub.publish(point_msg)
        self._valid_pub.publish(Bool(data=est.valid))
        self._staleness_pub.publish(Int32(data=est.staleness))


def main() -> None:  # pragma: no cover
    if not _ROS_AVAILABLE:
        raise ImportError("rclpy is required to run this node")
    rclpy.init()
    node = EstimatorNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":  # pragma: no cover
    main()
