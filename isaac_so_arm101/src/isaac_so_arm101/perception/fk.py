"""Left Piper forward kinematics: `left_base_link` -> `left_link6`.

Joint parameters (fixed origin xyz/rpy + revolute axis + limits) are PARSED
directly from the repo's `dual_piper.urdf` at import time — never hardcoded —
so this stays in sync with the URDF automatically. No external FK/kinematics
library is used; the chain is a plain product of per-joint homogeneous
transforms built from `geometry.rpy_to_matrix` / `geometry.axis_angle_to_matrix`.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import geometry

_URDF_PATH = (
    Path(__file__).resolve().parents[1] / "robots" / "dual_piper" / "dual_piper.urdf"
)
_LEFT_JOINT_NAMES = [f"left_joint{i}" for i in range(1, 7)]


@dataclass(frozen=True)
class JointParams:
    name: str
    xyz: np.ndarray  # (3,) fixed translation, parent-joint-frame
    rpy: np.ndarray  # (3,) fixed rotation (URDF roll/pitch/yaw), parent-joint-frame
    axis: np.ndarray  # (3,) unit revolute axis, in the joint's own (rotated) frame
    lower: float
    upper: float


def _parse_vec3(s: str | None, default: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    if s is None:
        return np.array(default, dtype=np.float64)
    return np.array([float(x) for x in s.split()], dtype=np.float64)


def load_left_arm_joints(urdf_path: Path | str = _URDF_PATH) -> list[JointParams]:
    """Parse `left_joint1..6` origin/axis/limit from a dual-Piper URDF file."""
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    joints_by_name = {j.get("name"): j for j in root.findall("joint")}

    params = []
    for name in _LEFT_JOINT_NAMES:
        joint = joints_by_name.get(name)
        if joint is None:
            raise ValueError(f"URDF at {urdf_path} has no joint named {name!r}")
        origin = joint.find("origin")
        xyz = _parse_vec3(origin.get("xyz") if origin is not None else None)
        rpy = _parse_vec3(origin.get("rpy") if origin is not None else None)
        axis_el = joint.find("axis")
        axis = _parse_vec3(axis_el.get("xyz") if axis_el is not None else None, default=(0.0, 0.0, 1.0))
        limit = joint.find("limit")
        lower = float(limit.get("lower")) if limit is not None and limit.get("lower") is not None else -np.pi
        upper = float(limit.get("upper")) if limit is not None and limit.get("upper") is not None else np.pi
        params.append(JointParams(name=name, xyz=xyz, rpy=rpy, axis=axis, lower=lower, upper=upper))
    return params


LEFT_ARM_JOINTS: list[JointParams] = load_left_arm_joints()


def joint_limits() -> tuple[np.ndarray, np.ndarray]:
    """(lower (6,), upper (6,)) joint limits, in URDF order left_joint1..6."""
    lower = np.array([j.lower for j in LEFT_ARM_JOINTS])
    upper = np.array([j.upper for j in LEFT_ARM_JOINTS])
    return lower, upper


def _origin_matrix(joint: JointParams) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = geometry.rpy_to_matrix(joint.rpy)
    T[:3, 3] = joint.xyz
    return T


def left_base_to_link6(joint_positions: np.ndarray) -> np.ndarray:
    """(6,) left-arm joint angles (rad) -> 4x4 `T_left_base_link6`."""
    joint_positions = np.asarray(joint_positions, dtype=np.float64)
    if joint_positions.shape != (6,):
        raise ValueError(f"expected 6 joint positions, got shape {joint_positions.shape}")

    T = np.eye(4)
    for joint, theta in zip(LEFT_ARM_JOINTS, joint_positions):
        T_origin = _origin_matrix(joint)
        T_revolute = np.eye(4)
        T_revolute[:3, :3] = geometry.axis_angle_to_matrix(joint.axis, float(theta))
        T = T @ T_origin @ T_revolute
    return T
