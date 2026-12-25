"""
Augmented Reality Compositor and Visual Scene Renderer.
"""

from typing import List, Optional, Tuple
import numpy as np
import cv2

from .camera import CameraParameters
from .marker import ArucoMarker, generate_marker
from .pose import estimate_marker_pose
from .projection import (
    build_coordinate_axes,
    build_cube,
    build_cube_faces,
    build_cylinder,
    build_pyramid,
    build_pyramid_faces,
)


def draw_axes(image: np.ndarray, pts_2d: np.ndarray, thickness: int = 2) -> np.ndarray:
    """
    Renders 3D coordinate frame axes on the image:
    X-axis: Red (0, 0, 255)
    Y-axis: Green (0, 255, 0)
    Z-axis: Blue (255, 0, 0)
    """
    out = image.copy()
    origin = tuple(np.round(pts_2d[0]).astype(int))
    x_pt = tuple(np.round(pts_2d[1]).astype(int))
    y_pt = tuple(np.round(pts_2d[2]).astype(int))
    z_pt = tuple(np.round(pts_2d[3]).astype(int))

    cv2.line(out, origin, x_pt, (0, 0, 255), thickness)
    cv2.line(out, origin, y_pt, (0, 255, 0), thickness)
    cv2.line(out, origin, z_pt, (255, 0, 0), thickness)
    return out


def draw_wireframe_mesh(
    image: np.ndarray,
    pts_2d: np.ndarray,
    edges: List[Tuple[int, int]],
    color: Tuple[int, int, int] = (0, 255, 255),
    thickness: int = 2
) -> np.ndarray:
    """
    Draws wireframe edges connecting 2D projected vertices.
    """
    out = image.copy()
    pts_int = np.round(pts_2d).astype(int)
    for i1, i2 in edges:
        p1 = tuple(pts_int[i1])
        p2 = tuple(pts_int[i2])
        cv2.line(out, p1, p2, color, thickness)
    return out


def draw_solid_mesh(
    image: np.ndarray,
    pts_2d: np.ndarray,
    faces: List[List[int]],
    colors: Optional[List[Tuple[int, int, int]]] = None,
    alpha: float = 0.6
) -> np.ndarray:
    """
    Draws solid/shaded polygon faces with alpha transparency blending.
    """
    overlay = image.copy()
    pts_int = np.round(pts_2d).astype(int)

    default_colors = [
        (255, 100, 100), (100, 255, 100), (100, 100, 255),
        (255, 255, 100), (255, 100, 255), (100, 255, 255)
    ]

    for idx, face in enumerate(faces):
        poly_pts = np.array([pts_int[i] for i in face], dtype=np.int32)
        face_color = colors[idx % len(colors)] if colors else default_colors[idx % len(default_colors)]
        cv2.fillPoly(overlay, [poly_pts], face_color)

    # Alpha blend overlay onto a copy so caller input is never mutated in place
    return cv2.addWeighted(overlay, alpha, image, 1.0 - alpha, 0)


def draw_marker_outline(
    image: np.ndarray,
    corners_2d: np.ndarray,
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2
) -> np.ndarray:
    """
    Draws green bounding perimeter and corner markers on detected planar tag.
    """
    out = image.copy()
    c_int = np.round(corners_2d).astype(int)
    for i in range(4):
        p1 = tuple(c_int[i])
        p2 = tuple(c_int[(i + 1) % 4])
        cv2.line(out, p1, p2, color, thickness)
        # Highlight top-left corner with small circle
        if i == 0:
            cv2.circle(out, p1, 4, (0, 0, 255), -1)
    return out


def warp_image_to_marker(
    frame: np.ndarray,
    overlay_image: np.ndarray,
    corners_2d: np.ndarray
) -> np.ndarray:
    """
    Replaces planar marker surface with an overlay image via homography perspective warp.
    """
    h_ov, w_ov = overlay_image.shape[:2]
    src_pts = np.array([
        [0, 0],
        [w_ov - 1, 0],
        [w_ov - 1, h_ov - 1],
        [0, h_ov - 1]
    ], dtype=np.float32)

    dst_pts = np.ascontiguousarray(corners_2d, dtype=np.float32).reshape(4, 2)

    # Compute homography
    H, _ = cv2.findHomography(src_pts, dst_pts)
    if H is None:
        return frame

    h_f, w_f = frame.shape[:2]
    warped = cv2.warpPerspective(overlay_image, H, (w_f, h_f))

    # Mask for warped region
    mask = np.zeros((h_f, w_f), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(dst_pts).astype(int), 255)

    # Composite
    out = frame.copy()
    mask_inv = cv2.bitwise_not(mask)
    bg = cv2.bitwise_and(out, out, mask=mask_inv)
    fg = cv2.bitwise_and(warped, warped, mask=mask)
    return cv2.add(bg, fg)


def create_synthetic_test_scene(
    width: int = 640,
    height: int = 480,
    marker_id: int = 42,
    marker_size_pixels: int = 160
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates a deterministic synthetic camera frame with a centered planar marker
    and slight perspective tilt, suitable for headless automated testing.
    Returns (scene_image, expected_corners).
    """
    scene = np.ones((height, width, 3), dtype=np.uint8) * 220
    # Add subtle background pattern
    cv2.rectangle(scene, (20, 20), (width - 20, height - 20), (200, 200, 200), 2)

    marker = generate_marker(marker_id, size_pixels=marker_size_pixels)
    if len(marker.shape) == 2:
        marker_bgr = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    else:
        marker_bgr = marker

    cx = width // 2
    cy = height // 2
    half_w = marker_size_pixels // 2
    half_h = marker_size_pixels // 2

    # Slight perspective perturbation for realistic 3D detection
    dst_corners = np.array([
        [cx - half_w + 10, cy - half_h + 5],
        [cx + half_w - 5,  cy - half_h - 10],
        [cx + half_w + 15, cy + half_h + 10],
        [cx - half_w - 10, cy + half_h - 5]
    ], dtype=np.float32)

    src_corners = np.array([
        [0, 0],
        [marker_size_pixels - 1, 0],
        [marker_size_pixels - 1, marker_size_pixels - 1],
        [0, marker_size_pixels - 1]
    ], dtype=np.float32)

    H, _ = cv2.findHomography(src_corners, dst_corners)
    warped_marker = cv2.warpPerspective(marker_bgr, H, (width, height))

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(dst_corners).astype(int), 255)
    mask_inv = cv2.bitwise_not(mask)

    bg = cv2.bitwise_and(scene, scene, mask=mask_inv)
    fg = cv2.bitwise_and(warped_marker, warped_marker, mask=mask)
    final_scene = cv2.add(bg, fg)

    return final_scene, dst_corners


def render_ar_scene(
    frame: np.ndarray,
    markers: List[ArucoMarker],
    camera: CameraParameters,
    object_type: str = "cube",
    include_axes: bool = True,
    overlay_texture: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    High-level scene compositor: detects pose for each marker,
    projects virtual 3D mesh, and blends overlay onto video frame.
    Supports 'cube', 'solid_cube', 'pyramid', 'solid_pyramid', 'cylinder', 'overlay'.
    """
    if len(frame.shape) == 2:
        output = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    else:
        output = frame.copy()

    for marker in markers:
        rvec, tvec = estimate_marker_pose(
            marker.corners,
            marker.size_meters,
            camera.get_camera_matrix(),
            camera.dist_coeffs
        )

        output = draw_marker_outline(output, marker.corners)

        if include_axes:
            axes_3d = build_coordinate_axes(length=marker.size_meters * 0.75)
            axes_2d = camera.project_points(axes_3d, rvec, tvec)
            output = draw_axes(output, axes_2d)

        if object_type == "cube":
            mesh_3d, edges = build_cube(size=marker.size_meters)
            mesh_2d = camera.project_points(mesh_3d, rvec, tvec)
            output = draw_wireframe_mesh(output, mesh_2d, edges, color=(0, 255, 255))

        elif object_type == "solid_cube":
            mesh_3d, edges, faces = build_cube_faces(size=marker.size_meters)
            mesh_2d = camera.project_points(mesh_3d, rvec, tvec)
            output = draw_solid_mesh(output, mesh_2d, faces, alpha=0.5)
            output = draw_wireframe_mesh(output, mesh_2d, edges, color=(255, 255, 255), thickness=1)

        elif object_type == "pyramid":
            mesh_3d, edges = build_pyramid(base_size=marker.size_meters, height=marker.size_meters * 1.2)
            mesh_2d = camera.project_points(mesh_3d, rvec, tvec)
            output = draw_wireframe_mesh(output, mesh_2d, edges, color=(255, 0, 255))

        elif object_type == "solid_pyramid":
            mesh_3d, edges, faces = build_pyramid_faces(base_size=marker.size_meters, height=marker.size_meters * 1.2)
            mesh_2d = camera.project_points(mesh_3d, rvec, tvec)
            output = draw_solid_mesh(output, mesh_2d, faces, alpha=0.5)
            output = draw_wireframe_mesh(output, mesh_2d, edges, color=(255, 255, 255), thickness=1)

        elif object_type == "cylinder":
            mesh_3d, edges = build_cylinder(radius=marker.size_meters * 0.35, height=marker.size_meters * 0.8)
            mesh_2d = camera.project_points(mesh_3d, rvec, tvec)
            output = draw_wireframe_mesh(output, mesh_2d, edges, color=(0, 200, 255))

        elif object_type == "overlay" and overlay_texture is not None:
            output = warp_image_to_marker(output, overlay_texture, marker.corners)

    return output
