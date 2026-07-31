"""Real-perception counterpart of the sim target-position estimator.

Pure Python + OpenCV + NumPy. No ROS2 or IsaacLab imports in this package —
`ros/` holds thin, untested node stubs behind guarded imports. Hardware (ZED X)
plugs in later; everything here is testable today with synthetic data.
"""
