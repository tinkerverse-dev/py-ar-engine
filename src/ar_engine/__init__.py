"""
Computer Vision Augmented Reality (AR) Engine.
Planar marker detection, 6-DOF pose estimation, and 3D virtual geometry rendering.
"""

from .camera import CameraParameters
from .marker import (
    ArucoMarker,
    generate_marker,
    detect_markers,
    order_corners_clockwise,
    decode_marker_bits,
)
from .pose import (
    estimate_marker_pose,
    compute_camera_pose,
    rodrigues_to_rotation_matrix,
    rotation_matrix_to_rodrigues,
    rotation_matrix_to_euler,
)
from .projection import (
    build_coordinate_axes,
    build_cube,
    build_cube_faces,
    build_pyramid,
    build_pyramid_faces,
    build_cylinder,
)
from .renderer import (
    draw_axes,
    draw_wireframe_mesh,
    draw_solid_mesh,
    draw_marker_outline,
    warp_image_to_marker,
    create_synthetic_test_scene,
    render_ar_scene,
)

__all__ = [
    "ArucoMarker",
    "CameraParameters",
    "build_coordinate_axes",
    "build_cube",
    "build_cube_faces",
    "build_cylinder",
    "build_pyramid",
    "build_pyramid_faces",
    "compute_camera_pose",
    "create_synthetic_test_scene",
    "decode_marker_bits",
    "detect_markers",
    "draw_axes",
    "draw_marker_outline",
    "draw_solid_mesh",
    "draw_wireframe_mesh",
    "estimate_marker_pose",
    "generate_marker",
    "order_corners_clockwise",
    "render_ar_scene",
    "rodrigues_to_rotation_matrix",
    "rotation_matrix_to_euler",
    "rotation_matrix_to_rodrigues",
    "warp_image_to_marker",
]
