"""Thin ROS2 node wrappers around the perception core. UNTESTED — hardware plugs in later.

Every module here guards its `rclpy`/`sensor_msgs`/etc. imports in a
try/except so importing `isaac_so_arm101.perception` (or running its test
suite) never requires a ROS2 install. Excluded from `perception/tests/`.
"""
