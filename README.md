# py-ar-engine

A planar augmented reality pipeline written in Python 3.11 using OpenCV and NumPy.

The engine generates and detects 4x4 binary fiducial markers, validates orientation-invariant corner ordering, solves 6-DOF camera pose via `cv2.solvePnP` (including IPPE Square and SQPnP multi-solver paths), and composites wireframe meshes, alpha-shaded solid geometry, and homography-warped textures back onto the scene.

## Architecture

```text
src/ar_engine/
|-- camera.py      # Pinhole intrinsic matrix K and distortion model
|-- marker.py      # 4x4 fiducial marker encoding, adaptive quad detection, and decoding
|-- pose.py        # solvePnP pose estimation, Rodrigues conversions, and camera-space inversion
|-- projection.py  # 3D cube, pyramid, cylinder, and axes geometry builders
|-- renderer.py    # Wireframe, solid face painter shading, homography warp, and synthetic scenes
`-- cli.py         # End-to-end synthetic scene render CLI
```

## Quick Start

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Generate a sample AR frame:

```bash
PYTHONPATH=src python -m ar_engine.cli --out /tmp/ar_demo.png
```

## Scope Boundaries

The marker dictionary uses a clean 4x4 planar parity code rather than external ArUco pretrained detector bindings so every bit-decoding stage remains inspectable. Live webcam capture is omitted from the default CLI so automated tests run deterministically in headless environments.

## License

MIT License. See [LICENSE](LICENSE).
