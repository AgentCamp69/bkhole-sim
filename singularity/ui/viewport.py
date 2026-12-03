"""The live OpenGL viewport: moderngl renders into Qt's framebuffer."""

from __future__ import annotations

import math
import time
from pathlib import Path

import moderngl
from PySide6.QtCore import QPointF, QTimer, Qt, Signal
from PySide6.QtGui import QCursor, QSurfaceFormat
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from ..config import SimulationConfig
from ..engine.camera import OrbitCamera, camera_from_config
from ..engine.renderer import Renderer, RenderStats
from ..physics.geodesics import RayTrace, trace_ray


def configure_surface_format() -> None:
    """Ask for a desktop core profile before any GL context is created.

    Qt otherwise falls back to OpenGL ES on some X servers, which the shaders
    (GLSL 4.30) do not target.
    """
    fmt = QSurfaceFormat()
    fmt.setRenderableType(QSurfaceFormat.OpenGL)
    fmt.setVersion(4, 3)
    fmt.setProfile(QSurfaceFormat.CoreProfile)
    fmt.setDepthBufferSize(0)
    fmt.setStencilBufferSize(0)
    fmt.setSamples(0)
    fmt.setSwapInterval(1)
    QSurfaceFormat.setDefaultFormat(fmt)


class GLViewport(QOpenGLWidget):
    statsChanged = Signal(object, float)
    cameraChanged = Signal()
    rayInspected = Signal(object, object)
    errorOccurred = Signal(str)

    def __init__(self, config: SimulationConfig, parent=None) -> None:
        configure_surface_format()
        super().__init__(parent)
        self.config = config
        self.camera: OrbitCamera = camera_from_config(config)
        self.camera.aspect = 16.0 / 9.0
        self.renderer: Renderer | None = None
        self.ctx: moderngl.Context | None = None
        self.fbo = None
        self._fbo_size: tuple[int, int] | None = None
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)
        self._timer.start()
        self._last_tick = time.perf_counter()
        self._wall = 0.0
        self._disk_time = 0.0
        self._paused = False
        self._fps = 0.0
        self._stats_accum = 0.0
        self._stats_frames = 0
        self._stats_last = 0.0
        self._last_stats: RenderStats | None = None

        self._drag_button: Qt.MouseButton | None = None
        self._last_mouse = QPointF()
        self._press_pos = QPointF()
        self._moved = 0.0
        self._ray: RayTrace | None = None
        self._ray_pixel: tuple[float, float] | None = None

        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.setCursor(Qt.CrossCursor)
        self.setMinimumSize(320, 200)
        self.setUpdateBehavior(QOpenGLWidget.NoPartialUpdate)

    # -- GL lifecycle -----------------------------------------------------

    def initializeGL(self) -> None:  # noqa: N802
        try:
            self.ctx = moderngl.create_context(require=430)
            # The Qt-owned FBO cannot be wrapped reliably during
            # initialisation: the viewport is still 0x0 and moderngl then
            # falls back to the (invisible) default framebuffer.  It is
            # detected again in paintGL once the widget has a real size.
            self.fbo = None
            self.renderer = Renderer(self.ctx)
        except Exception as exc:  # pragma: no cover - driver dependent
            self.renderer = None
            self.errorOccurred.emit(str(exc))

    def resizeGL(self, w: int, h: int) -> None:  # noqa: N802
        self._fbo_size = None
        if h > 0:
            self.camera.aspect = w / h
        self.cameraChanged.emit()

    def paintGL(self) -> None:  # noqa: N802
        if self.renderer is None or self.ctx is None:
            return
        ratio = self.devicePixelRatioF()
        width = max(2, int(round(self.width() * ratio)))
        height = max(2, int(round(self.height() * ratio)))
        if self.fbo is None or getattr(self.fbo, "glo", 0) == 0:
            try:
                self.ctx.viewport = (0, 0, width, height)
                self.fbo = self.ctx.detect_framebuffer(self.defaultFramebufferObject())
            except Exception as exc:  # pragma: no cover - driver dependent
                self.errorOccurred.emit(str(exc))
                return
            if self.fbo.glo == 0:
                return
        started = time.perf_counter()
        self.fbo.use()
        stats = self.renderer.render(
            self.config,
            self.camera,
            width,
            height,
            wall_time=self._wall,
            disk_time=self._disk_time,
            target=self.fbo,
        )
        self.ctx.finish()
        self._last_stats = stats

        elapsed = time.perf_counter() - started
        self._stats_accum += elapsed
        self._stats_frames += 1
        now = time.perf_counter()
        if now - self._stats_last > 0.25 and self._stats_frames:
            avg = self._stats_accum / max(self._stats_frames, 1)
            self._fps = 1.0 / max(avg, 1e-6)
            self._stats_accum = 0.0
            self._stats_frames = 0
            self._stats_last = now
            self.statsChanged.emit(stats, self._fps)

    def shutdown(self) -> None:
        if self.renderer is not None and self.ctx is not None:
            try:
                self.makeCurrent()
                self.renderer.release()
                self.doneCurrent()
            except Exception:
                pass
        self.renderer = None

    # -- per-frame state --------------------------------------------------

    def _tick(self) -> None:
        now = time.perf_counter()
        dt = min(max(now - self._last_tick, 0.0), 0.15)
        self._last_tick = now
        if not self._paused:
            self._wall += dt
            if self.config.disk.enabled:
                self._disk_time += dt * max(self.config.disk.time_scale, 0.0)
            if self.config.camera.auto_orbit:
                self.config.camera.azimuth = (
                    self.config.camera.azimuth + self.config.camera.orbit_speed * dt
                ) % 360.0
        self._sync_camera()

        # Fly mode: first-person camera controls
        if self.config.camera.fly_mode:
            dt = min(dt, 0.1)
            speed = self.config.camera.fly_speed * dt
            # Get current orientation
            yaw = math.radians(self.config.camera.yaw)
            pitch = math.radians(self.config.camera.pitch)
            # Forward direction
            forward = np.array([math.cos(yaw) * math.cos(pitch) - math.sin(pitch), math.sin(yaw) * math.cos(pitch), 0.0])
            right = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
            up = np.cross(forward, right)
            # Apply thrust from accumulated values
            self.config.camera.distance -= self.config.camera.fly_forward * speed
            # Keep distance reasonable
            self.config.camera.distance = max(3.5, min(200, self.config.camera.distance))
        if self.isVisible():
            self.update()

    def _sync_camera(self) -> None:
        cam = camera_from_config(self.config)
        cam.aspect = self.width() / max(self.height(), 1)
        self.camera = cam
        self.cameraChanged.emit()

    def set_paused(self, paused: bool) -> None:
        self._paused = paused

    @property
    def paused(self) -> bool:
        return self._paused

    def reset_animation(self) -> None:
        self._disk_time = 12.0
        self._wall = 0.0

    # -- input ------------------------------------------------------------

    def mousePressEvent(self, event) -> None:  # noqa: N802
        self.setFocus(Qt.MouseFocusReason)
        self._drag_button = event.button()
        self._last_mouse = event.position()
        self._press_pos = event.position()
        self._moved = 0.0
        if event.button() == Qt.LeftButton:
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_button is None:
            return
        delta = event.position() - self._last_mouse
        self._last_mouse = event.position()
        self._moved += abs(delta.x()) + abs(delta.y())
        cam = self.config.camera
        if self._drag_button == Qt.LeftButton:
            cam.azimuth = (cam.azimuth - delta.x() * 0.28) % 360.0
            cam.inclination = min(178.0, max(2.0, cam.inclination + delta.y() * 0.28))
        elif self._drag_button in (Qt.MiddleButton, Qt.RightButton):
            cam.yaw = min(18.0, max(-18.0, cam.yaw + delta.x() * 0.045))
            cam.pitch = min(18.0, max(-18.0, cam.pitch + delta.y() * 0.045))
        self.cameraChanged.emit()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        was_left = event.button() == Qt.LeftButton
        self._drag_button = None
        self.setCursor(Qt.CrossCursor if self.config.science.enabled else Qt.OpenHandCursor)
        if was_left and self._moved < 5.0 and self.config.science.enabled:
            self._inspect(event.position())
        elif was_left and self._moved < 5.0:
            self.setCursor(Qt.CrossCursor)

    def wheelEvent(self, event) -> None:  # noqa: N802
        delta = event.angleDelta().y()
        cam = self.config.camera
        cam.distance = min(300.0, max(4.5, cam.distance * math.exp(-delta * 0.0011)))
        self.cameraChanged.emit()
        event.accept()

    def _inspect(self, pos: QPointF) -> None:
        w, h = self.width(), self.height()
        u, v = self.camera.pixel_ray(pos.x(), pos.y(), w, h)
        try:
            direction = self.camera.world_ray(u, v)
            position = self.camera.world_position(self.config.spin)
            trace = trace_ray(
                self.config.black_hole.model,
                position,
                direction,
                spin=self.config.spin,
                step_scale=0.055,
                max_steps=4000,
                escape_radius=140.0,
                disk_inner=self.config.disk_inner,
                disk_outer=self.config.disk.outer_radius,
                disk_prograde=self.config.disk.prograde,
            )
        except Exception as exc:
            self.errorOccurred.emit(f"ray trace failed: {exc}")
            return
        self._ray = trace
        self._ray_pixel = (pos.x(), pos.y())
        self.rayInspected.emit(trace, self._ray_pixel)

    def clear_ray(self) -> None:
        self._ray = None
        self._ray_pixel = None
        self.rayInspected.emit(None, None)

    # -- capture ----------------------------------------------------------

    def screenshot(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        image = self.grabFramebuffer()
        image.save(str(path))
        return path

    def render_still(self, path: str | Path, width: int, height: int) -> Path:
        if self.renderer is None:
            raise RuntimeError("OpenGL renderer is not available")
        self.makeCurrent()
        try:
            cam = camera_from_config(self.config)
            cam.aspect = width / max(height, 1)
            return self.renderer.save_image(
                self.config,
                cam,
                path,
                width,
                height,
                wall_time=self._wall,
                disk_time=self._disk_time,
            )
        finally:
            if self.fbo is not None:
                try:
                    self.fbo.use()
                except Exception:
                    pass
            self.doneCurrent()
