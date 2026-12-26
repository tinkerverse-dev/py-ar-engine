# py-ar-engine

[![CI](https://github.com/tinkerverse-dev/py-ar-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/tinkerverse-dev/py-ar-engine/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A planar augmented reality pipeline written in Python using OpenCV and NumPy.

The engine synthesizes and detects 4x4 binary fiducial markers across grayscale, BGR, single-channel, and BGRA frames, validates outer border darkness and canonical rotation invariance, estimates 6-DOF pose via `cv2.solvePnP` (IPPE Square, SQPnP, and Iterative solvers), inverts world-to-camera transforms, and composites wireframe meshes, alpha-shaded solid geometry, and homography-warped textures without mutating source frames.

## Architecture

```text
Input Frame (Gray / BGR / BGRA)
   |
   v
marker.py      --> adaptive threshold -> convex quad -> 120x120 warp -> border check -> 4-rot decode
   |
   v
pose.py        --> cv2.solvePnP (IPPE Square / SQPnP / Iterative) -> (rvec, tvec) & camera pose inverse
   |
   v
projection.py  --> 3D axes, cube, pyramid, cylinder vertices & face definitions
   |
   v
renderer.py    --> camera.py projectPoints() -> wireframe, non-mutating solid alpha mesh, homography warp
```

```text
src/ar_engine/
|-- camera.py      # Pinhole intrinsic matrix K, distortion vector, and validated projectPoints
|-- marker.py      # 4x4 fiducial marker generator, multi-channel quad detector, 4-rotation decoder
|-- pose.py        # Multi-solver solvePnP, Rodrigues/Euler conversions, and camera-space inversion
|-- projection.py  # 3D cube, pyramid, cylinder, and coordinate-axes geometry builders
|-- renderer.py    # Wireframe, alpha-blended solid faces, homography texture warp, synthetic scenes
`-- cli.py         # End-to-end synthetic scene render CLI with validated image export
```

## Quick Start

Install the two curated dependencies and run the full test suite:

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -p "test_*.py" -v
```

Generate a sample AR frame with a projected 3D solid cube:

```bash
PYTHONPATH=src python -m ar_engine.cli --out /tmp/ar_demo.png --object solid_cube
```

Sample output:

```text
Detected markers: 1 | Object: solid_cube | Wrote: /tmp/ar_demo.png
```

## Design Trade-Offs and Scope

- **Self-contained 4x4 fiducial dictionary**: Markers use a black-bordered 4x4 binary grid canonicalized across all four 90-degree rotations instead of delegating to `cv2.aruco`, keeping thresholding, homography warping, and bit decoding explicit.
- **Multi-solver `solvePnP` support**: Defaults to `SOLVEPNP_IPPE_SQUARE` for planar ambiguity resolution, with `sqpnp` and `iterative` selectable and validated explicitly.
- **Headless-first synthetic scenes**: Live webcam capture is excluded from the default CLI so tests and CI run deterministically without camera hardware.
- **No depth-buffer occlusion**: Solid mesh rendering uses painter-style alpha blending over 2D projected faces rather than a full rasterized Z-buffer with real-world depth estimation.

## License

MIT License. See [LICENSE](LICENSE).
