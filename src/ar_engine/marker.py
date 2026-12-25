"""
Planar Fiducial Marker Generation and Detection Engine (ArUco-style).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
import cv2


@dataclass
class ArucoMarker:
    """
    Detected or synthetic planar fiducial marker.
    corners: 4x2 array of points ordered clockwise:
             [top-left, top-right, bottom-right, bottom-left].
    """
    id: int
    corners: np.ndarray
    size_meters: float = 0.10


def _to_gray_uint8(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.size == 0:
        raise ValueError("Input image must not be empty")
    if arr.ndim == 2:
        gray = arr.copy()
    elif arr.ndim == 3 and arr.shape[2] == 1:
        gray = arr[:, :, 0].copy()
    elif arr.ndim == 3 and arr.shape[2] == 3:
        gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        gray = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError(f"Unsupported image shape for marker detection: {arr.shape}")
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def order_corners_clockwise(pts: np.ndarray) -> np.ndarray:
    """
    Sort 4 coordinate points in clockwise order:
    Top-Left, Top-Right, Bottom-Right, Bottom-Left.
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)

    top_left = pts[np.argmin(s)]
    bottom_right = pts[np.argmax(s)]
    top_right = pts[np.argmin(diff)]
    bottom_left = pts[np.argmax(diff)]

    return np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float32)


def generate_marker(marker_id: int, size_pixels: int = 200, grid_bits: int = 4) -> np.ndarray:
    """
    Generates a deterministic synthetic planar marker with white margin,
    black outer border, and encoded binary grid.
    """
    if grid_bits <= 0:
        raise ValueError("grid_bits must be positive")
    if size_pixels <= 0:
        raise ValueError("size_pixels must be positive")

    margin = size_pixels // 8
    marker_area = size_pixels - 2 * margin
    border_width = marker_area // (grid_bits + 2)
    inner_size = marker_area - 2 * border_width
    cell_size = inner_size // grid_bits
    if border_width <= 0 or cell_size <= 0:
        raise ValueError(
            f"size_pixels={size_pixels} is too small for a {grid_bits}x{grid_bits} marker grid"
        )

    img = np.ones((size_pixels, size_pixels), dtype=np.uint8) * 255

    # Black outer border
    cv2.rectangle(
        img,
        (margin, margin),
        (size_pixels - margin, size_pixels - margin),
        0,
        -1,
    )

    inner_start = margin + border_width

    # Encode marker_id into grid_bits x grid_bits
    for r in range(grid_bits):
        for c in range(grid_bits):
            bit_index = r * grid_bits + c
            bit_val = (marker_id >> bit_index) & 1
            color = 255 if bit_val else 0
            x1 = inner_start + c * cell_size
            y1 = inner_start + r * cell_size
            x2 = x1 + cell_size
            y2 = y1 + cell_size
            cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)

    return img


def decode_marker_bits(warped_grid: np.ndarray, grid_bits: int = 4) -> Tuple[int, int]:
    """
    Evaluates 4 possible 90-degree rotations of the warped grid.
    Returns (canonical_marker_id, rotation_steps_clockwise).
    """
    if grid_bits <= 0:
        raise ValueError("grid_bits must be positive")
    h, w = warped_grid.shape[:2]
    cell_h = h // grid_bits
    cell_w = w // grid_bits
    if cell_h <= 0 or cell_w <= 0:
        raise ValueError(f"warped_grid shape {warped_grid.shape} too small for grid_bits={grid_bits}")

    bits = np.zeros((grid_bits, grid_bits), dtype=np.uint8)
    for r in range(grid_bits):
        for c in range(grid_bits):
            cell = warped_grid[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w]
            mean_val = np.mean(cell)
            bits[r, c] = 1 if mean_val > 127 else 0

    candidates = []
    current = bits
    for rot in range(4):
        val = 0
        for r in range(grid_bits):
            for c in range(grid_bits):
                bit_idx = r * grid_bits + c
                if current[r, c]:
                    val |= 1 << bit_idx
        candidates.append((val, rot))
        current = np.rot90(current, -1)

    best_val, best_rot = min(candidates, key=lambda x: x[0])
    return best_val, best_rot


def detect_markers(image: np.ndarray, grid_bits: int = 4, min_area: float = 200.0) -> List[ArucoMarker]:
    """
    Detects planar quadrilaterals, extracts bit patterns via homography warp,
    and returns list of detected ArucoMarker objects.
    """
    if grid_bits <= 0:
        raise ValueError("grid_bits must be positive")
    gray = _to_gray_uint8(image)
    if gray.shape[0] < 12 or gray.shape[1] < 12:
        return []

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 2,
    )

    contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    detected: List[ArucoMarker] = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)

        if len(approx) == 4 and cv2.isContourConvex(approx):
            pts = approx.reshape(4, 2).astype(np.float32)
            ordered = order_corners_clockwise(pts)

            warp_size = 120
            dst = np.array(
                [
                    [0, 0],
                    [warp_size - 1, 0],
                    [warp_size - 1, warp_size - 1],
                    [0, warp_size - 1],
                ],
                dtype=np.float32,
            )

            M = cv2.getPerspectiveTransform(ordered, dst)
            warped = cv2.warpPerspective(gray, M, (warp_size, warp_size))

            border_crop = warp_size // (grid_bits + 2)

            top_b = np.mean(warped[:border_crop, :])
            bot_b = np.mean(warped[-border_crop:, :])
            left_b = np.mean(warped[:, :border_crop])
            right_b = np.mean(warped[:, -border_crop:])
            if max(top_b, bot_b, left_b, right_b) > 120:
                continue

            inner_grid = warped[border_crop : warp_size - border_crop, border_crop : warp_size - border_crop]
            if inner_grid.shape[0] < grid_bits or inner_grid.shape[1] < grid_bits:
                continue

            mean_inner = np.mean(inner_grid)
            if mean_inner < 10 or mean_inner > 245:
                continue

            marker_id, rot_steps = decode_marker_bits(inner_grid, grid_bits)
            aligned_corners = np.roll(ordered, -rot_steps, axis=0)

            existing_idx = next((i for i, m in enumerate(detected) if m.id == marker_id), None)
            if existing_idx is None:
                detected.append(ArucoMarker(id=marker_id, corners=aligned_corners))
            else:
                old_area = cv2.contourArea(order_corners_clockwise(detected[existing_idx].corners))
                if area > old_area:
                    detected[existing_idx] = ArucoMarker(id=marker_id, corners=aligned_corners)

    return detected
