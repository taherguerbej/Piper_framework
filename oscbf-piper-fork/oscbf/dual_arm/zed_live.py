"""Live ZED feed while jogging a single Piper via PyBullet GUI sliders.

Run:
    python -m oscbf.dual_arm.zed_live

Drag the 6 joint sliders in the PyBullet GUI window. A second OpenCV
window ("ZED left | depth") shows the live RGB + normalized depth from
`zed_left_camera_frame_optical`. Press 'q' in the OpenCV window or close
PyBullet to quit.
"""
from __future__ import annotations

import time
import numpy as np
import cv2
import pybullet as p
import pybullet_data

from oscbf.assets import ASSETS_DIR
from oscbf.dual_arm.zed_render import ZedCamera


def _spawn_cube(pos, half=0.04, rgba=(0.95, 0.25, 0.15, 1.0)):
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[half] * 3, rgbaColor=rgba)
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[half] * 3)
    return p.createMultiBody(0.0, col, vis, basePosition=list(pos))


def main():
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, 0)
    p.loadURDF("plane.urdf")

    urdf = str(ASSETS_DIR / "piper" / "piper.urdf")
    robot = p.loadURDF(urdf, basePosition=[0, 0, 0], useFixedBase=True)

    rev = [j for j in range(p.getNumJoints(robot))
           if p.getJointInfo(robot, j)[2] == p.JOINT_REVOLUTE][:6]

    q_init = [0.0, 1.2, -1.2, 0.0, 0.5, 0.0]
    sliders = []
    for i, (j, q) in enumerate(zip(rev, q_init)):
        info = p.getJointInfo(robot, j)
        lo, hi = info[8], info[9]
        if lo >= hi:
            lo, hi = -3.14, 3.14
        sliders.append(p.addUserDebugParameter(f"q{i+1}", lo, hi, q))
        p.resetJointState(robot, j, q)

    # Static red cube ~30 cm in front of the LEFT optical frame at q_init.
    p.stepSimulation()
    cam_L = ZedCamera(p, robot, frame="zed_left_camera_frame_optical")
    cam_R = ZedCamera(p, robot, frame="zed_right_camera_frame_optical")
    pos, R = cam_L.optical_pose()
    _spawn_cube(pos + 0.30 * (R @ np.array([0, 0, 1.0])))

    print(f"[zed_live] left  link index = {cam_L.link_index}")
    print(f"[zed_live] right link index = {cam_R.link_index}")
    print("[zed_live] drag sliders in PyBullet; press 'q' in OpenCV window to quit.")

    win = "ZED  left | right | depth(L)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    def _depth_to_bgr(depth, near, far):
        d = np.clip(depth, near, far)
        d = ((d - near) / (far - near) * 255.0).astype(np.uint8)
        return cv2.cvtColor(d, cv2.COLOR_GRAY2BGR)

    try:
        while p.isConnected():
            for j, s in zip(rev, sliders):
                p.resetJointState(robot, j, p.readUserDebugParameter(s))
            p.stepSimulation()

            rgb_L, depth_L = cam_L.render()
            rgb_R, _ = cam_R.render()
            bgr_L = cv2.cvtColor(rgb_L, cv2.COLOR_RGB2BGR)
            bgr_R = cv2.cvtColor(rgb_R, cv2.COLOR_RGB2BGR)
            d_view = _depth_to_bgr(depth_L, cam_L.near, cam_L.far)
            cv2.imshow(win, np.hstack([bgr_L, bgr_R, d_view]))

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            time.sleep(1 / 60.0)
    finally:
        cv2.destroyAllWindows()
        if p.isConnected():
            p.disconnect()


if __name__ == "__main__":
    main()
