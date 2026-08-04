"""Standalone ZED renderer smoke test (single Piper, no dual env, no CBF).

Loads one Piper into PyBullet DIRECT mode, puts a colored cube ~0.3 m
in front of `zed_left_camera_frame_optical`, grabs one frame, and saves
the RGB and a normalized-depth preview.
"""
from __future__ import annotations

import os
import numpy as np
import cv2
import pybullet as p
import pybullet_data

from oscbf.assets import ASSETS_DIR
from oscbf.dual_arm.zed_render import ZedCamera


def _spawn_cube(pos, half=0.04, rgba=(0.95, 0.25, 0.15, 1.0)):
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[half] * 3, rgbaColor=rgba)
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[half] * 3)
    return p.createMultiBody(baseMass=0.0,
                             baseCollisionShapeIndex=col,
                             baseVisualShapeIndex=vis,
                             basePosition=list(pos))


def main():
    p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, 0)
    p.loadURDF("plane.urdf")

    urdf = str(ASSETS_DIR / "piper" / "piper.urdf")
    robot = p.loadURDF(urdf, basePosition=[0, 0, 0], useFixedBase=True)

    # Revolute joint indices.
    rev = [j for j in range(p.getNumJoints(robot))
           if p.getJointInfo(robot, j)[2] == p.JOINT_REVOLUTE]
    assert len(rev) >= 6, f"expected >=6 revolute joints, got {len(rev)}"
    # Gripper points roughly forward (+X world) with link6 axis aligned.
    q_init = [0.0, 1.2, -1.2, 0.0, 0.5, 0.0]
    for j, q in zip(rev[:6], q_init):
        p.resetJointState(robot, j, float(q))
    # Force-update kinematics before reading link state.
    p.stepSimulation()

    cam = ZedCamera(p, robot, frame="zed_left_camera_frame_optical")

    pos, R = cam.optical_pose()
    forward = R @ np.array([0.0, 0.0, 1.0])
    cube_pos = pos + 0.30 * forward
    cube = _spawn_cube(cube_pos)
    p.stepSimulation()

    rgb, depth = cam.render()

    out_rgb = "/tmp/zed_smoke_rgb.png"
    out_depth = "/tmp/zed_smoke_depth.png"
    cv2.imwrite(out_rgb, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    # Normalize depth (clip to camera far) to a viewable 0..255 image.
    d = np.clip(depth, cam.near, cam.far)
    d_view = ((d - cam.near) / (cam.far - cam.near) * 255.0).astype(np.uint8)
    cv2.imwrite(out_depth, d_view)

    print("=" * 60)
    print(f"link index for zed_left_camera_frame_optical: {cam.link_index}")
    print(f"optical pos (world): {np.round(pos, 4).tolist()}")
    print(f"optical forward (+Z) world: {np.round(forward, 4).tolist()}")
    print(f"cube  pos   (world): {np.round(cube_pos, 4).tolist()}")
    print(f"depth at center px : {float(depth[depth.shape[0]//2, depth.shape[1]//2]):.4f} m")
    print(f"depth min/max      : {float(depth.min()):.3f} / {float(depth.max()):.3f} m")
    print(f"wrote {out_rgb} ({rgb.shape}) and {out_depth} ({depth.shape})")
    print(f"file sizes: rgb={os.path.getsize(out_rgb)}B depth={os.path.getsize(out_depth)}B")

    p.disconnect()


if __name__ == "__main__":
    main()
