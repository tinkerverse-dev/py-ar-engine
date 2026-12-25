"""CLI demo generating a synthetic AR marker scene with a projected 3D cube overlay."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import cv2

from .camera import CameraParameters
from .marker import detect_markers
from .renderer import create_synthetic_test_scene, render_ar_scene


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Render synthetic AR scene PNG")
    parser.add_argument("--out", default="ar_demo.png")
    parser.add_argument(
        "--object",
        choices=["cube", "solid_cube", "pyramid", "solid_pyramid", "cylinder"],
        default="solid_cube",
    )
    args = parser.parse_args(argv)

    cam = CameraParameters.create_ideal(640, 480)
    scene, _ = create_synthetic_test_scene(width=640, height=480, marker_id=3)
    markers = detect_markers(scene)
    rendered = render_ar_scene(scene, markers, cam, object_type=args.object)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        ok = cv2.imwrite(str(out), rendered)
    except cv2.error as exc:
        print(f"Error: failed to write image {out}: {exc}", file=sys.stderr)
        return 1
    if not ok:
        print(f"Error: cv2.imwrite failed for {out}", file=sys.stderr)
        return 1
    print(f"Detected markers: {len(markers)} | Object: {args.object} | Wrote: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
