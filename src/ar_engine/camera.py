"""
Pinhole Camera Model and Calibration Matrix for Augmented Reality.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple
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

    def __post_init__(self):
        if self.dist_coeffs is None:
            self.dist_coeffs = np.zeros((5, 1), dtype=np.float64)
        elif isinstance(self.dist_coeffs, (list, tuple)):
            self.dist_coeffs = np.array(self.dist_coeffs, dtype=np.float64).reshape(-1, 1)

    @classmethod
    def create_ideal(cls, width: int = 640, height: int = 480, fov_degrees: float = 60.0) -> "CameraParameters":
        """
        Creates an ideal pinhole camera parameter set with zero lens distortion.
        """
        fov_rad = np.deg2rad(fov_degrees)
        focal_length = (width / 2.0) / np.tan(fov_rad / 2.0)
        return cls(
            fx=float(focal_length),
            fy=float(focal_length),
            cx=float(width / 2.0),
            cy=float(height / 2.0),
            dist_coeffs=np.zeros((5, 1), dtype=np.float64)
        )

    def get_camera_matrix(self) -> np.ndarray:
        """
        Returns the standard 3x3 intrinsic camera calibration matrix K.
        """
        return np.array([
            [self.fx, 0.0, self.cx],
            [0.0, self.fy, self.cy],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)

    def project_points(self, object_points_3d: np.ndarray, rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
        """
        Projects 3D points in object coordinate frame to 2D image coordinates.
        Input points shape: (N, 3) or (N, 1, 3).
        Returns shape: (N, 2).
        """
        pts_3d = np.ascontiguousarray(object_points_3d, dtype=np.float64)
        if pts_3d.ndim == 2:
            pts_3d = pts_3d.reshape(-1, 1, 3)

        projected, _ = cv2.projectPoints(
            pts_3d,
            rvec.astype(np.float64),
            tvec.astype(np.float64),
            self.get_camera_matrix(),
            self.dist_coeffs
        )
        return projected.reshape(-1, 2)

