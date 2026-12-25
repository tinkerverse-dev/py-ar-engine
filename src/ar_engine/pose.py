"""
3D Pose Estimation via Direct Linear Transformation (DLT) and solvePnP.
Computes 6-DOF camera-to-marker spatial transformation (Rotation and Translation).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple
import numpy as np
import cv2

_VALID_SOLVERS = ("ippe", "iterative", "sqpnp")


def estimate_marker_pose(
    corners: np.ndarray,
    marker_length: float,
    camera_matrix: np.ndarray,
    dist_coeffs: Optional[np.ndarray] = None,
    method: str = "ippe",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes 3D pose (rvec, tvec) of a planar marker from its 4 2D image corners.
    Corners should be ordered clockwise: [TL, TR, BR, BL].
    Method can be 'ippe', 'iterative', or 'sqpnp'.
    """
    s = float(marker_length)
    if not math.isfinite(s) or s <= 0.0:
        raise ValueError("marker_length must be finite and positive")

    m_lower = method.lower()
    if m_lower not in _VALID_SOLVERS:
        raise ValueError(f"Unsupported solvePnP method {method!r}; expected one of {_VALID_SOLVERS}")

    img_points = np.ascontiguousarray(corners, dtype=np.float64).reshape(-1, 2)
    if img_points.shape != (4, 2):
        raise ValueError(f"Expected 4 marker corners with shape (4, 2), got {img_points.shape}")

    half_s = s / 2.0
    obj_points = np.array(
        [
            [-half_s,  half_s, 0.0],
            [ half_s,  half_s, 0.0],
            [ half_s, -half_s, 0.0],
            [-half_s, -half_s, 0.0],
        ],
        dtype=np.float64,
    )

    if dist_coeffs is None:
        dist_coeffs = np.zeros((5, 1), dtype=np.float64)

    if m_lower == "ippe":
        pnp_flag = getattr(cv2, "SOLVEPNP_IPPE_SQUARE", cv2.SOLVEPNP_ITERATIVE)
    elif m_lower == "sqpnp":
        pnp_flag = getattr(cv2, "SOLVEPNP_SQPNP", cv2.SOLVEPNP_ITERATIVE)
    else:
        pnp_flag = cv2.SOLVEPNP_ITERATIVE

    success, rvec, tvec = cv2.solvePnP(
        obj_points,
        img_points,
        np.ascontiguousarray(camera_matrix, dtype=np.float64),
        np.ascontiguousarray(dist_coeffs, dtype=np.float64),
        flags=pnp_flag,
    )

    if not success:
        raise RuntimeError("Failed to compute marker pose via solvePnP")

    return rvec, tvec


def compute_camera_pose(rvec: np.ndarray, tvec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes the inverted pose of the camera in the world/marker coordinate frame.
    Given: X_camera = R * X_world + t
    Inverts: X_world = R^T * X_camera - R^T * t
    Returns: (R_camera, t_camera_position).
    """
    R = rodrigues_to_rotation_matrix(rvec)
    R_cam = R.T
    t_cam = -R_cam @ np.ascontiguousarray(tvec, dtype=np.float64).reshape(3, 1)
    return R_cam, t_cam.reshape(3)


def rodrigues_to_rotation_matrix(rvec: np.ndarray) -> np.ndarray:
    """
    Converts 3x1 compact Rodrigues rotation vector to 3x3 orthonormal SO(3) matrix.
    """
    R, _ = cv2.Rodrigues(np.ascontiguousarray(rvec, dtype=np.float64))
    return R


def rotation_matrix_to_rodrigues(R: np.ndarray) -> np.ndarray:
    """
    Converts 3x3 rotation matrix to 3x1 Rodrigues rotation vector.
    """
    rvec, _ = cv2.Rodrigues(np.ascontiguousarray(R, dtype=np.float64))
    return rvec


def rotation_matrix_to_euler(R: np.ndarray) -> Tuple[float, float, float]:
    """
    Decomposes 3x3 rotation matrix into Euler angles (Pitch, Yaw, Roll) in degrees.
    """
    sy = np.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    singular = sy < 1e-6

    if not singular:
        x = np.arctan2(R[2, 1], R[2, 2])
        y = np.arctan2(-R[2, 0], sy)
        z = np.arctan2(R[1, 0], R[0, 0])
    else:
        x = np.arctan2(-R[1, 2], R[1, 1])
        y = np.arctan2(-R[2, 0], sy)
        z = 0

    return float(np.rad2deg(x)), float(np.rad2deg(y)), float(np.rad2deg(z))
