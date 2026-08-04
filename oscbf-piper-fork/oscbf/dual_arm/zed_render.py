"""ZED X renderer for the Piper wrist-mounted camera.

Renders RGB + linear depth from the URDF frame `zed_left_camera_frame_optical`
in REP-103 optical convention (+Z out the lens, +Y down, +X right) via PyBullet.

Usage:
    cam = ZedCamera(p, body_id, frame="zed_left_camera_frame_optical")
    rgb, depth = cam.render()
"""
from __future__ import annotations

import numpy as np


# ZED X — native 1920x1200, ~110 deg horizontal FOV.
ZED_HFOV_DEG = 110.0
ZED_NATIVE_W, ZED_NATIVE_H = 1920, 1200
RENDER_W, RENDER_H = 384, 240          # ~5x downscale, same 16:10 aspect
NEAR, FAR = 0.05, 5.0


def _find_link_index(p, body_id: int, link_name: str) -> int:
    for j in range(p.getNumJoints(body_id)):
        # getJointInfo[12] is the child-link name (bytes).
        if p.getJointInfo(body_id, j)[12].decode() == link_name:
            return j
    raise ValueError(f"link {link_name!r} not found on body {body_id}")


def _projection_matrix(p, hfov_deg: float, w: int, h: int,
                       near: float, far: float):
    aspect = w / h
    # PyBullet's computeProjectionMatrixFOV takes *vertical* FOV.
    vfov = 2.0 * np.degrees(np.arctan(np.tan(np.radians(hfov_deg) / 2.0) / aspect))
    return p.computeProjectionMatrixFOV(vfov, aspect, near, far)


class ZedCamera:
    def __init__(self, p, body_id: int,
                 frame: str = "zed_left_camera_frame_optical",
                 width: int = RENDER_W, height: int = RENDER_H,
                 hfov_deg: float = ZED_HFOV_DEG,
                 near: float = NEAR, far: float = FAR):
        self.p = p
        self.body_id = body_id
        self.link_index = _find_link_index(p, body_id, frame)
        self.frame = frame
        self.w, self.h = width, height
        self.near, self.far = near, far
        self.proj = _projection_matrix(p, hfov_deg, width, height, near, far)

    # ---------------------------------------------------------------- pose
    def optical_pose(self):
        """Return (pos[3], R[3,3]) of the optical link in world frame."""
        ls = self.p.getLinkState(self.body_id, self.link_index,
                                 computeForwardKinematics=True)
        pos = np.array(ls[4], float)         # world link frame position
        orn = ls[5]                          # world link frame orientation
        R = np.array(self.p.getMatrixFromQuaternion(orn)).reshape(3, 3)
        return pos, R

    # -------------------------------------------------------------- render
    def render(self):
        pos, R = self.optical_pose()
        # REP-103 optical: +Z forward (out the lens), +Y down, +X right.
        forward_w = R @ np.array([0.0, 0.0, 1.0])
        down_w = R @ np.array([0.0, 1.0, 0.0])
        up_w = -down_w                       # PyBullet wants world-up of image
        target = pos + forward_w
        view = self.p.computeViewMatrix(pos.tolist(), target.tolist(),
                                        up_w.tolist())

        _, _, rgba, zbuf, _ = self.p.getCameraImage(
            self.w, self.h, view, self.proj,
            renderer=self.p.ER_BULLET_HARDWARE_OPENGL,
        )
        rgb = np.asarray(rgba, dtype=np.uint8).reshape(self.h, self.w, 4)[:, :, :3]

        z = np.asarray(zbuf, dtype=np.float32).reshape(self.h, self.w)
        # PyBullet returns the OpenGL non-linear depth buffer in [0,1].
        depth_m = (self.far * self.near) / (self.far - (self.far - self.near) * z)
        depth_m = depth_m.astype(np.float32)
        return rgb, depth_m

    grab = render
