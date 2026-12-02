#!/usr/bin/env python3
"""Render a still of SINGULARITY without opening a window.

Examples::

    python scripts/render_still.py --preset gargantua --quality ultra --size 2560x1440
    python scripts/render_still.py --preset m87 --quality high --size 1920x1080 --exposure 0.3
    python scripts/render_still.py --list-presets
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import moderngl
from PIL import Image

from singularity.config import SimulationConfig
from singularity.engine.camera import camera_from_config
from singularity.engine.renderer import Renderer
from singularity.presets import PRESETS, apply_preset


def parse_size(text: str) -> tuple[int, int]:
    try:
        w, h = text.lower().replace("×", "x").split("x")
        width, height = int(w), int(h)
    except Exception:
        raise argparse.ArgumentTypeError("size must be WIDTHxHEIGHT") from None
    if width < 64 or height < 64:
        raise argparse.ArgumentTypeError("size must be at least 64x64")
    return width, height


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render a SINGULARITY still with EGL.")
    parser.add_argument("--preset", default="sgr_a", choices=sorted(PRESETS))
    parser.add_argument("--quality", default="high", choices=["low", "medium", "high", "ultra", "insane"])
    parser.add_argument("--size", type=parse_size, default=(1920, 1080))
    parser.add_argument("--output", "-o", type=Path, default=Path("renders/still.png"))
    parser.add_argument("--distance", type=float)
    parser.add_argument("--inclination", type=float)
    parser.add_argument("--azimuth", type=float)
    parser.add_argument("--fov", type=float)
    parser.add_argument("--spin", type=float)
    parser.add_argument("--exposure", type=float)
    parser.add_argument("--no-disk", action="store_true")
    parser.add_argument("--time", type=float, default=12.0, help="disk animation time")
    parser.add_argument("--list-presets", action="store_true")
    args = parser.parse_args(argv)

    if args.list_presets:
        for p in PRESETS.values():
            print(f"{p.key:14s} {p.label:22s} {p.description.splitlines()[0]}")
        return 0

    config = SimulationConfig()
    config = apply_preset(config, args.preset)
    config.render.quality = args.quality
    if args.distance is not None:
        config.camera.distance = args.distance
    if args.inclination is not None:
        config.camera.inclination = args.inclination
    if args.azimuth is not None:
        config.camera.azimuth = args.azimuth
    if args.fov is not None:
        config.camera.fov = args.fov
    if args.spin is not None:
        config.black_hole.spin = args.spin
    if args.exposure is not None:
        config.render.exposure = args.exposure
    if args.no_disk:
        config.disk.enabled = False
    config.validate()

    width, height = args.size
    ctx = moderngl.create_standalone_context(backend="egl", require=430)
    print(f"GPU: {ctx.info.get('GL_RENDERER', 'unknown')}")
    renderer = Renderer(ctx)
    cam = camera_from_config(config)
    cam.aspect = width / height
    try:
        arr = renderer.render_to_image(
            config, cam, width, height, wall_time=0.0, disk_time=args.time
        )
    finally:
        renderer.release()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, "RGB").save(args.output)
    stats = renderer.last_stats
    print(
        f"{args.output}  {width}x{height}  render {stats.render_width}x{stats.render_height}  "
        f"{stats.frame_ms:.0f} ms  {args.preset} / {args.quality}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
