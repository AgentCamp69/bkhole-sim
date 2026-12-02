"""Application entry point.

``python main.py`` starts the desktop interface.  The command line accepts a
preset, a quality level and an optional screenshot target, which is handy for
scripted captures::

    python main.py --preset gargantua --quality high
    python main.py --preset m87 --screenshot m87.png --size 1920x1080
"""

from __future__ import annotations

import argparse
import sys

from .config import QUALITY_ORDER, SimulationConfig
from .presets import PRESETS, apply_preset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="singularity",
        description="General-relativistic black hole visualiser.",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        default=None,
        help="astrophysical target to load at start-up",
    )
    parser.add_argument(
        "--quality",
        choices=list(QUALITY_ORDER),
        default=None,
        help="render quality preset",
    )
    parser.add_argument(
        "--size",
        default=None,
        metavar="WxH",
        help="initial window size, for example 1600x900",
    )
    parser.add_argument(
        "--fullscreen",
        action="store_true",
        help="start in fullscreen with the interface hidden",
    )
    parser.add_argument(
        "--screenshot",
        default=None,
        metavar="PATH",
        help="render one still at the given path and exit",
    )
    parser.add_argument(
        "--screenshot-size",
        default="1920x1080",
        metavar="WxH",
        help="resolution of --screenshot (default 1920x1080)",
    )
    return parser


def parse_size(text: str) -> tuple[int, int]:
    try:
        width, height = (int(part) for part in text.lower().split("x", 1))
    except (ValueError, TypeError):
        raise argparse.ArgumentTypeError(f"expected WxH, got {text!r}") from None
    if width < 320 or height < 200:
        raise argparse.ArgumentTypeError("size must be at least 320x200")
    return width, height


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from .ui import theme
    from .ui.main_window import MainWindow, load_config

    QApplication.setAttribute(Qt.AA_ShareOpenGLContexts, True)
    app = QApplication(sys.argv[:1])
    app.setApplicationName("SINGULARITY")
    app.setApplicationDisplayName("SINGULARITY")
    app.setOrganizationName("SINGULARITY")
    theme.install(app)

    config: SimulationConfig
    if args.preset is not None:
        config = apply_preset(SimulationConfig(), args.preset)
    else:
        config = load_config()
    if args.quality is not None:
        config.render.quality = args.quality
    if args.screenshot is not None:
        return _render_screenshot(app, config, args)

    window = MainWindow(config)
    if args.size:
        width, height = parse_size(args.size)
        window.resize(width, height)
    window.show()
    if args.fullscreen:
        window.showFullScreen()
        window.toggle_ui()
    return app.exec()


def _render_screenshot(app, config: SimulationConfig, args) -> int:
    """Render a still without showing the window (offscreen GL context)."""
    from pathlib import Path

    import moderngl

    from .engine.camera import camera_from_config
    from .engine.renderer import Renderer

    width, height = parse_size(args.screenshot_size)
    try:
        context = moderngl.create_standalone_context(backend="egl", require=430)
    except Exception as exc:  # pragma: no cover - driver dependent
        print(f"error: could not create an offscreen GL context: {exc}", file=sys.stderr)
        return 1
    renderer = Renderer(context)
    try:
        camera = camera_from_config(config)
        camera.aspect = width / max(height, 1)
        output = renderer.save_image(
            config,
            camera,
            Path(args.screenshot),
            width,
            height,
            wall_time=0.0,
            disk_time=18.0,
        )
    finally:
        renderer.release()
    print(f"wrote {output}  ({width}x{height}, {config.render.quality})")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
