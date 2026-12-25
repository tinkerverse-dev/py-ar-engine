"""CLI smoke and adversarial regression tests for ar_engine."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ar_engine.camera import CameraParameters
from ar_engine.marker import detect_markers, generate_marker
from ar_engine.pose import estimate_marker_pose
from ar_engine.projection import build_cube_faces
from ar_engine.renderer import create_synthetic_test_scene, draw_solid_mesh


class TestArCliAndHardening(unittest.TestCase):
    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        root = Path(__file__).resolve().parents[1]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(root / "src")
        return subprocess.run(
            [sys.executable, "-m", "ar_engine.cli", *args],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
        )

    def test_cli_exports_png_and_handles_bad_extension(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "ar.png"
            proc = self._run_cli("--out", str(out))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(out.is_file())
            self.assertEqual(out.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

            bad = Path(tmp) / "ar.unsupportedext"
            bad_proc = self._run_cli("--out", str(bad))
            self.assertEqual(bad_proc.returncode, 1)

    def test_camera_and_pose_validation_guards(self) -> None:
        with self.assertRaises(ValueError):
            CameraParameters.create_ideal(width=0, height=480)
        with self.assertRaises(ValueError):
            CameraParameters.create_ideal(width=640, height=480, fov_degrees=180.0)
        cam = CameraParameters.create_ideal(640, 480)
        empty = cam.project_points(np.empty((0, 3)), np.zeros((3, 1)), np.array([[0.0], [0.0], [1.0]]))
        self.assertEqual(empty.shape, (0, 2))

        corners = np.array([[100, 100], [200, 100], [200, 200], [100, 200]], dtype=np.float32)
        with self.assertRaises(ValueError):
            estimate_marker_pose(corners, 0.0, cam.get_camera_matrix())
        with self.assertRaises(ValueError):
            estimate_marker_pose(corners, 0.1, cam.get_camera_matrix(), method="invalid")
        with self.assertRaises(ValueError):
            estimate_marker_pose(corners[:3], 0.1, cam.get_camera_matrix())

    def test_marker_bgra_single_channel_and_small_guards(self) -> None:
        scene, _ = create_synthetic_test_scene(width=640, height=480, marker_id=3)
        bgra = cv2.cvtColor(scene, cv2.COLOR_BGR2BGRA)
        markers = detect_markers(bgra)
        self.assertEqual(len(markers), 1)
        self.assertEqual(markers[0].id, 3)

        gray_3d = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)[:, :, np.newaxis]
        markers_1ch = detect_markers(gray_3d)
        self.assertEqual(len(markers_1ch), 1)

        tiny = np.zeros((4, 4, 3), dtype=np.uint8)
        self.assertEqual(detect_markers(tiny), [])

        with self.assertRaises(ValueError):
            detect_markers(np.empty((0, 0), dtype=np.uint8))
        with self.assertRaises(ValueError):
            generate_marker(3, size_pixels=4, grid_bits=4)

    def test_draw_solid_mesh_does_not_mutate_input(self) -> None:
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        snapshot = frame.copy()
        _, _, faces = build_cube_faces(1.0)
        pts = np.array([[20, 20], [60, 20], [60, 60], [20, 60], [25, 15], [65, 15], [65, 55], [25, 55]], dtype=np.float64)
        out = draw_solid_mesh(frame, pts, faces, alpha=0.5)
        self.assertTrue(np.array_equal(frame, snapshot))
        self.assertGreater(int(out.sum()), 0)
