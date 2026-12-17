"""
Comprehensive Unit Test Suite for Computer Vision Augmented Reality Engine.
Covers Camera Matrix, Marker Detection, Pose Estimation, 3D Geometry, and Compositor.
"""

import os
import sys
import unittest
import numpy as np
import cv2

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from ar_engine.camera import CameraParameters
from ar_engine.marker import (
    ArucoMarker,
    generate_marker,
    detect_markers,
    order_corners_clockwise,
    decode_marker_bits,
)
from ar_engine.pose import (
    estimate_marker_pose,
    compute_camera_pose,
    rodrigues_to_rotation_matrix,
    rotation_matrix_to_rodrigues,
    rotation_matrix_to_euler,
)
from ar_engine.projection import (
    build_coordinate_axes,
    build_cube,
    build_cube_faces,
    build_pyramid,
    build_pyramid_faces,
    build_cylinder,
)
from ar_engine.renderer import (
    draw_axes,
    draw_wireframe_mesh,
    draw_solid_mesh,
    draw_marker_outline,
    warp_image_to_marker,
    create_synthetic_test_scene,
    render_ar_scene,
)


class TestArEngine(unittest.TestCase):

    def setUp(self):
        self.camera = CameraParameters.create_ideal(width=640, height=480, fov_degrees=60.0)

    # 1. Camera Calibration Model Tests
    def test_camera_parameters_creation_and_matrix(self):
        K = self.camera.get_camera_matrix()
        self.assertEqual(K.shape, (3, 3))
        self.assertEqual(K[0, 2], 320.0)  # cx
        self.assertEqual(K[1, 2], 240.0)  # cy
        self.assertEqual(K[2, 2], 1.0)
        self.assertAlmostEqual(K[0, 0], K[1, 1])  # square pixels (fx == fy)

    def test_camera_distortion_coefficients(self):
        cam = CameraParameters(fx=500.0, fy=500.0, cx=320.0, cy=240.0, dist_coeffs=[-0.1, 0.05, 0.0, 0.0, 0.0])
        self.assertEqual(cam.dist_coeffs.shape, (5, 1))
        pt3d = np.array([[0.1, 0.1, 1.0]], dtype=np.float64)
        rvec = np.zeros((3, 1), dtype=np.float64)
        tvec = np.zeros((3, 1), dtype=np.float64)
        proj = cam.project_points(pt3d, rvec, tvec)
        self.assertEqual(proj.shape, (1, 2))

    def test_estimate_marker_pose_invalid(self):
        # Degenerate collinear points
        degenerate_corners = np.array([[0, 0], [0, 10], [0, 20], [0, 30]], dtype=np.float32)
        with self.assertRaises((RuntimeError, cv2.error)):
            estimate_marker_pose(degenerate_corners, 0.10, self.camera.get_camera_matrix())

    def test_ideal_camera_projection(self):
        # Point directly along optical axis at Z=2.0
        pt3d = np.array([[0.0, 0.0, 2.0]], dtype=np.float64)
        rvec = np.zeros((3, 1), dtype=np.float64)
        tvec = np.zeros((3, 1), dtype=np.float64)
        projected = self.camera.project_points(pt3d, rvec, tvec)
        # Should project exactly onto principal point (320, 240)
        self.assertAlmostEqual(projected[0, 0], 320.0, places=3)
        self.assertAlmostEqual(projected[0, 1], 240.0, places=3)

    # 2. Marker Generation and Detection Tests
    def test_generate_marker_dimensions_and_quiet_border(self):
        marker = generate_marker(marker_id=42, size_pixels=200, grid_bits=4)
        self.assertEqual(marker.shape, (200, 200))
        # Margin should be white (255)
        self.assertEqual(marker[5, 5], 255)
        self.assertEqual(marker[195, 195], 255)
        # Outer border should be black (0)
        margin = 200 // 8
        self.assertEqual(marker[margin + 2, margin + 2], 0)

    def test_order_corners_clockwise(self):
        # Permuted rectangle corners
        unordered = np.array([[100, 200], [10, 20], [100, 20], [10, 200]], dtype=np.float32)
        ordered = order_corners_clockwise(unordered)
        # Ordered should be TL, TR, BR, BL
        self.assertTrue(np.allclose(ordered[0], [10, 20]))   # TL
        self.assertTrue(np.allclose(ordered[1], [100, 20]))  # TR
        self.assertTrue(np.allclose(ordered[2], [100, 200])) # BR
        self.assertTrue(np.allclose(ordered[3], [10, 200]))  # BL

    def test_decode_marker_bits_invariance_to_rotation(self):
        # 4x4 binary pattern with unique marker ID
        grid = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.uint8) * 255

        id_0, rot_0 = decode_marker_bits(grid, grid_bits=4)
        # Rotate by 90 deg clockwise
        grid_rot90 = np.rot90(grid, -1)
        id_90, rot_90 = decode_marker_bits(grid_rot90, grid_bits=4)
        # Canonical marker ID must match
        self.assertEqual(id_0, id_90)
        self.assertEqual((rot_0 - rot_90) % 4, 1)

    def test_detect_synthetic_marker_end_to_end(self):
        scene = np.ones((480, 640), dtype=np.uint8) * 255
        marker_id = 9
        marker = generate_marker(marker_id, size_pixels=160, grid_bits=4)
        # Paste into scene center
        scene[160:320, 240:400] = marker

        detected = detect_markers(scene, grid_bits=4)
        self.assertGreaterEqual(len(detected), 1)
        self.assertEqual(detected[0].id, marker_id)
        self.assertEqual(detected[0].corners.shape, (4, 2))

    # 3. Pose Estimation & 3D Math Tests
    def test_rodrigues_round_trip(self):
        rvec_orig = np.array([[0.1], [0.2], [0.3]], dtype=np.float64)
        R = rodrigues_to_rotation_matrix(rvec_orig)
        rvec_back = rotation_matrix_to_rodrigues(R)
        self.assertTrue(np.allclose(rvec_orig, rvec_back, atol=1e-6))

    def test_rotation_matrix_to_euler(self):
        # Identity rotation has 0 Euler angles
        R_ident = np.eye(3, dtype=np.float64)
        pitch, yaw, roll = rotation_matrix_to_euler(R_ident)
        self.assertAlmostEqual(pitch, 0.0, places=4)
        self.assertAlmostEqual(yaw, 0.0, places=4)
        self.assertAlmostEqual(roll, 0.0, places=4)

    def test_estimate_marker_pose_centered(self):
        # Symmetrical square corners centered in front of camera at distance Z
        corners = np.array([
            [260.0, 180.0],  # TL
            [380.0, 180.0],  # TR
            [380.0, 300.0],  # BR
            [260.0, 300.0]   # BL
        ], dtype=np.float32)

        rvec, tvec = estimate_marker_pose(
            corners,
            marker_length=0.10,
            camera_matrix=self.camera.get_camera_matrix(),
            dist_coeffs=self.camera.dist_coeffs,
            method="ippe"
        )
        self.assertEqual(rvec.shape, (3, 1))
        self.assertEqual(tvec.shape, (3, 1))
        # Marker is directly in front, so tvec Z must be positive (> 0.2 meters)
        self.assertGreater(tvec[2, 0], 0.2)
        # X and Y should be nearly zero since it's centered
        self.assertAlmostEqual(tvec[0, 0], 0.0, places=1)
        self.assertAlmostEqual(tvec[1, 0], 0.0, places=1)

    def test_ippe_and_sqpnp_solvers(self):
        corners = np.array([
            [240.0, 160.0],
            [400.0, 160.0],
            [400.0, 320.0],
            [240.0, 320.0]
        ], dtype=np.float32)
        K = self.camera.get_camera_matrix()

        rvec_ippe, tvec_ippe = estimate_marker_pose(corners, 0.10, K, method="ippe")
        rvec_iter, tvec_iter = estimate_marker_pose(corners, 0.10, K, method="iterative")
        # Z-depths should closely match across solvers
        self.assertAlmostEqual(tvec_ippe[2, 0], tvec_iter[2, 0], places=1)

    def test_compute_camera_pose(self):
        rvec = np.array([[0.0], [0.0], [0.0]], dtype=np.float64)
        tvec = np.array([[0.0], [0.0], [1.5]], dtype=np.float64)
        R_cam, t_cam = compute_camera_pose(rvec, tvec)
        self.assertTrue(np.allclose(R_cam, np.eye(3)))
        # Camera is at Z = -1.5 relative to marker
        self.assertAlmostEqual(t_cam[2], -1.5, places=3)

    # 4. Geometry Generation Tests
    def test_cube_geometry(self):
        verts, edges = build_cube(size=0.10)
        self.assertEqual(verts.shape, (8, 3))
        self.assertEqual(len(edges), 12)
        # Check Z values: 4 vertices at Z=0, 4 at Z=-0.10
        self.assertEqual(np.count_nonzero(verts[:, 2] == 0.0), 4)
        self.assertEqual(np.count_nonzero(verts[:, 2] == -0.10), 4)

    def test_build_cube_and_pyramid_faces(self):
        verts_c, edges_c, faces_c = build_cube_faces(size=0.10)
        self.assertEqual(len(faces_c), 6)
        for face in faces_c:
            self.assertEqual(len(face), 4)

        verts_p, edges_p, faces_p = build_pyramid_faces(base_size=0.08, height=0.10)
        self.assertEqual(len(faces_p), 5)
        self.assertEqual(len(faces_p[0]), 4)  # base
        self.assertEqual(len(faces_p[1]), 3)  # triangular side

    def test_build_cylinder_geometry(self):
        verts, edges = build_cylinder(radius=0.03, height=0.06, segments=12)
        self.assertEqual(verts.shape, (24, 3))
        # 12 bottom + 12 top + 12 vertical struts = 36 edges
        self.assertEqual(len(edges), 36)

    def test_pyramid_geometry(self):
        verts, edges = build_pyramid(base_size=0.10, height=0.15)
        self.assertEqual(verts.shape, (5, 3))
        self.assertEqual(len(edges), 8)
        self.assertEqual(list(verts[4]), [0.0, 0.0, -0.15])

    def test_coordinate_axes_geometry(self):
        axes = build_coordinate_axes(length=0.04)
        self.assertEqual(axes.shape, (4, 3))
        self.assertEqual(list(axes[0]), [0.0, 0.0, 0.0])     # Origin
        self.assertEqual(list(axes[1]), [0.04, 0.0, 0.0])    # X
        self.assertEqual(list(axes[2]), [0.0, 0.04, 0.0])    # Y
        self.assertEqual(list(axes[3]), [0.0, 0.0, -0.04])   # Z

    # 5. Rendering and Compositor Tests
    def test_draw_wireframe_mesh_pixel_modification(self):
        canvas = np.zeros((200, 200, 3), dtype=np.uint8)
        pts_2d = np.array([
            [50, 50],
            [150, 50],
            [150, 150],
            [50, 150]
        ], dtype=np.float64)
        edges = [(0, 1), (1, 2), (2, 3), (3, 0)]

        out = draw_wireframe_mesh(canvas, pts_2d, edges, color=(0, 255, 255), thickness=1)
        self.assertTrue(np.any(out[50, 100] == [0, 255, 255]))

    def test_draw_solid_mesh_alpha_blending(self):
        canvas = np.ones((200, 200, 3), dtype=np.uint8) * 100
        pts_2d = np.array([[40, 40], [160, 40], [160, 160], [40, 160]], dtype=np.float64)
        faces = [[0, 1, 2, 3]]
        colors = [(200, 0, 0)]

        out = draw_solid_mesh(canvas, pts_2d, faces, colors=colors, alpha=0.5)
        # Center pixel (100, 100) should be blended between 100 and (200, 0, 0)
        self.assertEqual(out.shape, (200, 200, 3))
        self.assertNotEqual(out[100, 100, 0], 100)

    def test_warp_image_to_marker(self):
        frame = np.ones((480, 640, 3), dtype=np.uint8) * 50
        overlay = np.zeros((100, 100, 3), dtype=np.uint8)
        overlay[:] = (0, 255, 0)  # Pure green

        corners = np.array([[200, 150], [350, 150], [350, 300], [200, 300]], dtype=np.float32)
        composited = warp_image_to_marker(frame, overlay, corners)

        self.assertEqual(composited.shape, (480, 640, 3))
        # Center of marker (250, 225) should now be green
        self.assertEqual(list(composited[225, 250]), [0, 255, 0])

    def test_create_synthetic_test_scene_and_detect(self):
        scene, expected_corners = create_synthetic_test_scene(
            width=640, height=480, marker_id=42, marker_size_pixels=160
        )
        self.assertEqual(scene.shape, (480, 640, 3))
        # Detect marker in the synthetic scene
        detected = detect_markers(scene, grid_bits=4)
        self.assertGreaterEqual(len(detected), 1)
        self.assertEqual(detected[0].id, 42)

    def test_render_ar_scene_cube(self):
        frame = np.ones((480, 640, 3), dtype=np.uint8) * 200
        marker_corners = np.array([
            [200.0, 150.0],
            [360.0, 150.0],
            [360.0, 310.0],
            [200.0, 310.0]
        ], dtype=np.float32)

        marker = ArucoMarker(id=5, corners=marker_corners, size_meters=0.10)
        rendered = render_ar_scene(frame, [marker], self.camera, object_type="cube", include_axes=True)

        self.assertEqual(rendered.shape, (480, 640, 3))
        self.assertTrue(np.any(rendered != frame))

    def test_render_ar_scene_solid_and_cylinder(self):
        frame = np.ones((480, 640, 3), dtype=np.uint8) * 180
        marker_corners = np.array([
            [200.0, 150.0],
            [360.0, 150.0],
            [360.0, 310.0],
            [200.0, 310.0]
        ], dtype=np.float32)
        marker = ArucoMarker(id=12, corners=marker_corners, size_meters=0.10)

        # Solid cube
        res_solid = render_ar_scene(frame, [marker], self.camera, object_type="solid_cube", include_axes=False)
        self.assertTrue(np.any(res_solid != frame))

        # Solid pyramid
        res_pyr = render_ar_scene(frame, [marker], self.camera, object_type="solid_pyramid", include_axes=False)
        self.assertTrue(np.any(res_pyr != frame))

        # Cylinder
        res_cyl = render_ar_scene(frame, [marker], self.camera, object_type="cylinder", include_axes=False)
        self.assertTrue(np.any(res_cyl != frame))

        # Overlay texture
        tex = np.ones((50, 50, 3), dtype=np.uint8) * 255
        res_ov = render_ar_scene(frame, [marker], self.camera, object_type="overlay", overlay_texture=tex)
        self.assertTrue(np.any(res_ov != frame))


if __name__ == "__main__":
    unittest.main()
