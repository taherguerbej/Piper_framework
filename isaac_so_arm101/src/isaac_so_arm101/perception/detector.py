"""ArUco marker detection, kept behind a detector-agnostic interface.

`DetectionResult` and `detect_marker()` never leak ArUco-specific types to
callers (no `cv2.aruco.*` objects escape this module) so a future AprilTag
detector could implement the same signature as a drop-in replacement.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

DEFAULT_DICTIONARY = cv2.aruco.DICT_4X4_50


@dataclass
class DetectionResult:
    marker_id: int
    corners_px: np.ndarray  # (4, 2) float, order: TL, TR, BR, BL
    center_px: np.ndarray  # (2,) float (u, v)
    T_cam_marker: np.ndarray  # (4, 4) homogeneous transform, from solvePnP
    reprojection_error_px: float


def _get_dictionary(dictionary: int) -> "cv2.aruco.Dictionary":
    return cv2.aruco.getPredefinedDictionary(dictionary)


def _detect_raw(gray: np.ndarray, dictionary_id: int) -> tuple[list[np.ndarray], np.ndarray | None]:
    """Returns (corners, ids) using the new ArucoDetector API, falling back to the legacy free functions."""
    dictionary = _get_dictionary(dictionary_id)
    if hasattr(cv2.aruco, "ArucoDetector"):
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 5
        params.cornerRefinementMaxIterations = 60
        params.cornerRefinementMinAccuracy = 0.01
        detector = cv2.aruco.ArucoDetector(dictionary, params)
        corners, ids, _rejected = detector.detectMarkers(gray)
    else:  # pragma: no cover - legacy OpenCV (<4.7) fallback
        params = cv2.aruco.DetectorParameters_create()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 5
        params.cornerRefinementMaxIterations = 60
        params.cornerRefinementMinAccuracy = 0.01
        corners, ids, _rejected = cv2.aruco.detectMarkers(gray, dictionary, parameters=params)
    return corners, ids


def _reprojection_error_px(
    obj_points: np.ndarray, img_points: np.ndarray, rvec: np.ndarray, tvec: np.ndarray, K: np.ndarray, dist: np.ndarray
) -> float:
    projected, _ = cv2.projectPoints(obj_points, rvec, tvec, K, dist)
    projected = projected.reshape(-1, 2)
    return float(np.linalg.norm(projected - img_points, axis=1).mean())


def detect_marker(
    rgb: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    marker_size_m: float,
    dictionary: int = DEFAULT_DICTIONARY,
) -> DetectionResult | None:
    """Detect the first ArUco marker in `rgb`, or return None if none is found.

    `K` is the 3x3 camera intrinsic matrix, `dist` the OpenCV distortion
    coefficients (may be all-zero / length-0 for an undistorted synthetic
    image). `T_cam_marker` maps points in the marker frame (marker plane,
    z=0) into the camera OPTICAL frame (see geometry.py conventions).
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY) if rgb.ndim == 3 else rgb
    corners, ids = _detect_raw(gray, dictionary)
    if ids is None or len(corners) == 0:
        return None

    marker_corners = corners[0].reshape(4, 2).astype(np.float64)
    marker_id = int(ids[0][0])

    half = marker_size_m / 2.0
    obj_points = np.array(
        [[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0]],
        dtype=np.float64,
    )
    dist = np.zeros(5, dtype=np.float64) if dist is None else np.asarray(dist, dtype=np.float64)

    ok, rvec, tvec = cv2.solvePnP(obj_points, marker_corners, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return None

    R, _ = cv2.Rodrigues(rvec)
    T_cam_marker = np.eye(4)
    T_cam_marker[:3, :3] = R
    T_cam_marker[:3, 3] = tvec.reshape(3)

    reproj_err = _reprojection_error_px(obj_points, marker_corners, rvec, tvec, K, dist)
    center = marker_corners.mean(axis=0)

    return DetectionResult(
        marker_id=marker_id,
        corners_px=marker_corners,
        center_px=center,
        T_cam_marker=T_cam_marker,
        reprojection_error_px=reproj_err,
    )
