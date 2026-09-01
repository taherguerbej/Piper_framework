#!/usr/bin/env python3
"""Diagnose the frozen v3 teacher frame against the dual-Piper ZED URDF frame.

This is deliberately read-only.  It obtains the teacher transform from
``perception.geometry.T_link6_optical()`` and parses the fixed-joint chain in
the checked-in URDF; it does not start Isaac Sim or alter any configuration.
"""

from __future__ import annotations

import ast
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from isaac_so_arm101.perception import geometry  # noqa: E402


TRAINING_CFG = REPO_ROOT / "src/isaac_so_arm101/training/dual_piper_teacher_env_cfg.py"
URDF_PATH = REPO_ROOT / "src/isaac_so_arm101/robots/dual_piper/dual_piper.urdf"
START_LINK = "left_link6"
POSITION_TOLERANCE_M = 1e-6
ANGLE_TOLERANCE_DEG = 1e-4


def _training_offset_from_source() -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Read the frozen-v3 offset literals without importing Isaac Lab."""
    values: dict[str, tuple[float, ...]] = {}
    tree = ast.parse(TRAINING_CFG.read_text(), filename=str(TRAINING_CFG))
    wanted = {"ZED_OPTICAL_OFFSET_POS", "ZED_OPTICAL_OFFSET_QUAT"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in wanted:
                values[node.targets[0].id] = tuple(ast.literal_eval(node.value))
    missing = wanted - values.keys()
    if missing:
        raise ValueError(f"could not find {sorted(missing)} in {TRAINING_CFG}")
    return values["ZED_OPTICAL_OFFSET_POS"], values["ZED_OPTICAL_OFFSET_QUAT"]


def _origin_transform(joint: ET.Element) -> np.ndarray:
    origin = joint.find("origin")
    xyz = tuple(float(v) for v in (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split())
    rpy = tuple(float(v) for v in (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split())
    T = np.eye(4)
    T[:3, :3] = geometry.rpy_to_matrix(rpy)
    T[:3, 3] = xyz
    return T


def _urdf_zed_optical_transform() -> tuple[np.ndarray, tuple[str, ...], tuple[str, ...]]:
    """Compose the actual fixed path from left_link6 to the left ZED optical link."""
    root = ET.parse(URDF_PATH).getroot()
    child_to_joint: dict[str, ET.Element] = {}
    for joint in root.findall("joint"):
        child = joint.find("child")
        if child is not None and child.get("link"):
            child_to_joint[child.get("link")] = joint

    candidates = sorted(
        link for link in child_to_joint
        if link.startswith("left_zed_") and "left_camera" in link and link.endswith("_optical")
    )
    if len(candidates) != 1:
        raise ValueError(f"expected one left ZED optical link in {URDF_PATH}, found {candidates}")
    target_link = candidates[0]

    reversed_chain: list[ET.Element] = []
    current = target_link
    while current != START_LINK:
        joint = child_to_joint.get(current)
        if joint is None:
            raise ValueError(f"no URDF parent joint from {START_LINK!r} to {target_link!r}")
        if joint.get("type") != "fixed":
            raise ValueError(f"URDF path contains non-fixed joint {joint.get('name')!r}")
        parent = joint.find("parent")
        if parent is None or not parent.get("link"):
            raise ValueError(f"joint {joint.get('name')!r} has no parent link")
        reversed_chain.append(joint)
        current = parent.get("link")

    chain = tuple(reversed(reversed_chain))
    T = geometry.compose_transforms(*(_origin_transform(joint) for joint in chain))
    joint_names = tuple(joint.get("name", "<unnamed>") for joint in chain)
    link_names = (START_LINK,) + tuple(
        joint.find("child").get("link") for joint in chain  # type: ignore[union-attr]
    )
    return T, joint_names, link_names


def _format_vector(value: np.ndarray, precision: int = 8) -> str:
    return np.array2string(value, precision=precision, suppress_small=True)


def _print_frame(name: str, T: np.ndarray) -> None:
    position, quat = geometry.matrix_to_pose(T)
    R = T[:3, :3]
    print(f"{name}:")
    print(f"  position (m): {_format_vector(position)}")
    print(f"  quaternion (wxyz): {_format_vector(quat)}")
    print(f"  rotation matrix:\n{np.array2string(R, precision=8, suppress_small=True)}")
    print(f"  +X: {_format_vector(R[:, 0])}")
    print(f"  +Y: {_format_vector(R[:, 1])}")
    print(f"  +Z: {_format_vector(R[:, 2])}")


def main() -> int:
    teacher_T = geometry.T_link6_optical()
    training_pos, training_quat = _training_offset_from_source()
    training_T = geometry.pose_to_matrix(training_pos, training_quat)
    if not np.allclose(teacher_T, training_T, atol=1e-10, rtol=0.0):
        print("=== Optical Frame Diagnostic ===\n")
        print("Result:\n  SOURCE CONFLICT")
        print("geometry.T_link6_optical() disagrees with the frozen v3 training constants.")
        _print_frame("geometry.T_link6_optical()", teacher_T)
        _print_frame("Frozen v3 training constants", training_T)
        return 2

    urdf_T, chain, links = _urdf_zed_optical_transform()
    teacher_R, urdf_R = teacher_T[:3, :3], urdf_T[:3, :3]
    position_error_m = float(np.linalg.norm(teacher_T[:3, 3] - urdf_T[:3, 3]))
    R_rel = teacher_R.T @ urdf_R
    relative_angle_deg = float(np.degrees(np.arccos(np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0))))
    z_teacher, z_urdf = teacher_R[:, 2], urdf_R[:, 2]
    optical_axis_angle_deg = float(np.degrees(np.arccos(np.clip(np.dot(z_teacher, z_urdf), -1.0, 1.0))))

    print("=== Optical Frame Diagnostic ===\n")
    _print_frame("Teacher frame (geometry.T_link6_optical())", teacher_T)
    print()
    print(f"URDF link chain: {' -> '.join(links)}")
    print(f"URDF fixed joints: {' -> '.join(chain)}")
    _print_frame("URDF ZED optical frame", urdf_T)
    print("\nComparison:")
    print(f"  position error: {position_error_m * 1000.0:.6f} mm")
    print(f"  relative rotation: {relative_angle_deg:.6f} deg")
    print(f"  optical-axis angle: {optical_axis_angle_deg:.6f} deg")

    matches = position_error_m <= POSITION_TOLERANCE_M and relative_angle_deg <= ANGLE_TOLERANCE_DEG
    print("\nResult:")
    print(f"  {'MATCH' if matches else 'MISMATCH'}")
    return 0 if matches else 1


if __name__ == "__main__":
    raise SystemExit(main())
