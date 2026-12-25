"""
Pinhole Camera Model and Calibration Matrix for Augmented Reality.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional
import numpy as np
import cv2


@dataclass
class CameraParameters:
    """
    Intrinsic camera calibration parameters and lens distortion coefficients.
    """
    fx: float
    fy: float
    cx: float
    cy: float
    dist_coeffs: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.fx) and math.isfinite(self.fy)) or self.fx <= 0.0 or self.fy <= 0.0:
            raise ValueError("Focal lengths fx and fy must be finite and positive")
        if not (math.isfinite(self.cx) and math.isfinite(self.cy)):
            raise ValueError("Principal point (cx, cy) must be finite")
        if self.dist_coeffs is None:
            self.dist_coeffs = np.zeros((5, 1), dtype=np.float64)
        elif isinstance(self.dist_coeffs, (list, tuple)):
            self.dist_coeffs = np.array(self.dist_coeffs, dtype=np.float64).reshape(-1, 1)

    @classmethod
    def create_ideal(cls, width: int = 640, height: int = 480, fov_degrees: float = 60.0) -> "CameraParameters":
        """
        Creates an ideal pinhole camera parameter set with zero lens distortion.
        """
        if width <= 0 or height <= 0:
            raise ValueError("Camera width and height must be positive")
        if not math.isfinite(fov_degrees) or not (0.0 < fov_degrees < 180.0):
            raise ValueError("fov_degrees must be strictly between 0 and 180")
        fov_rad = np.deg2rad(fov_degrees)
        focal_length = (width / 2.0) / np.tan(fov_rad / 2.0)
        return cls(
            fx=float(focal_length),
            fy=float(focal_length),
            cx=float(width / 2.0),
            cy=float(height / 2.0),
            dist_coeffs=np.zeros((5, 1), dtype=np.float64),
        )

    def get_camera_matrix(self) -> np.ndarray:
        """
        Returns the standard 3x3 intrinsic camera calibration matrix K.
        """
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def project_points(self, object_points_3d: np.ndarray, rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
        """
        Projects 3D points in object coordinate frame to 2D image coordinates.
        Input points shape: (N, 3) or (N, 1, 3).
        Returns shape: (N, 2).
        """
        pts_3d = np.ascontiguousarray(object_points_3d, dtype=np.float64)
        if pts_3d.size == 0:
            return np.empty((0, 2), dtype=np.float64)
        if pts_3d.ndim == 2:
            if pts_3d.shape[1] != 3:
                raise ValueError(f"Expected (N, 3) object points, got shape {pts_3d.shape}")
            pts_3d = pts_3d.reshape(-1, 1, 3)
        elif pts_3d.ndim != 3 or pts_3d.shape[2] != 3:
            raise ValueError(f"Expected (N, 3) or (N, 1, 3) object points, got shape {pts_3d.shape}")

        projected, _ = cv2.projectPoints(
            pts_3d,
            np.ascontiguousarray(rvec, dtype=np.float64),
            np.ascontiguousarray(tvec, dtype=np.float64),
            self.get_camera_matrix(),
            self.dist_coeffs,
        )
        return projected.reshape(-1, 2)
