"""CLI demo generating a synthetic AR marker scene with a projected 3D cube overlay."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .camera import CameraParameters
from .marker import detect_markers
from .renderer import create_synthetic_test_scene, render_ar_scene


def main() -> int:
    parser = argparse.ArgumentParser(description="Render synthetic AR scene PNG")
    parser.add_argument("--out", default="ar_demo.png")
    args = parser.parse_args()

    cam = CameraParameters.create_ideal(640, 480)
    scene, _ = create_synthetic_test_scene(width=640, height=480, marker_id=3)
    markers = detect_markers(scene)
    rendered = render_ar_scene(scene, markers, cam, object_type="solid_cube")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), rendered)
    print(f"Detected markers: {len(markers)} | Wrote: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
