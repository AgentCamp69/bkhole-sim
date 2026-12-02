"""Scientific overlay: shadow, photon ring, ISCO and click-traced geodesics."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from ..engine.camera import OrbitCamera
from ..physics.geodesics import RayTrace
from . import theme


class ScienceOverlay(QWidget):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_NoSystemBackground)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self._config = None
        self._camera: OrbitCamera | None = None
        self._ray: RayTrace | None = None
        self._ray_pixel: tuple[float, float] | None = None
        self._shadow_cache: tuple | None = None
        self._shadow_points: list[tuple[float, float]] | None = None
        self._photon_points: list[tuple[float, float]] | None = None
        self._photon_cache: tuple | None = None

    # -- state ------------------------------------------------------------

    def set_context(self, config, camera: OrbitCamera) -> None:
        self._config = config
        self._camera = camera

    def set_ray(self, trace: RayTrace | None, pixel: tuple[float, float] | None) -> None:
        self._ray = trace
        self._ray_pixel = pixel
        self.update()

    def set_enabled(self, enabled: bool) -> None:
        self.setVisible(enabled)
        if enabled:
            self.raise_()
            self.update()

    # -- cache ------------------------------------------------------------

    def _key(self) -> tuple:
        c = self._config
        if c is None:
            return ()
        return (
            round(c.spin, 4),
            round(c.camera.inclination, 2),
            round(c.camera.distance, 2),
            round(c.camera.fov, 2),
            round(c.camera.yaw, 3),
            round(c.camera.pitch, 3),
            self.width(),
            self.height(),
            bool(c.science.show_grid),
        )

    def _ensure_curves(self) -> None:
        if self._camera is None or self._config is None:
            return
        w, h = self.width(), self.height()
        if w < 4 or h < 4:
            return
        key = self._key()
        if key == self._shadow_cache and self._shadow_points is not None:
            return
        cam = self._camera
        spin = self._config.spin
        self._shadow_points = [
            cam.screen_point(ax, ay, w, h)
            for ax, ay in cam.shadow_curve_local(spin, samples=280)
        ]
        raw = cam.photon_ring_local(spin, samples=200)
        pts: list[tuple[float, float] | None] = []
        for ax, ay in raw:
            if math.isnan(ax) or math.isnan(ay):
                pts.append(None)
            else:
                pts.append(cam.screen_point(ax, ay, w, h))
        self._photon_points = pts
        self._shadow_cache = key

    # -- painting ---------------------------------------------------------

    def paintEvent(self, event) -> None:  # noqa: N802
        if self._config is None or not self._config.science.enabled:
            return
        self._ensure_curves()
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.Antialiasing, True)
            painter.setRenderHint(QPainter.TextAntialiasing, True)
            self._draw_grid(painter)
            self._draw_shadow(painter)
            self._draw_photon_ring(painter)
            self._draw_isco(painter)
            self._draw_ray(painter)
            self._draw_marker(painter)
            self._draw_legend(painter)
        finally:
            painter.end()

    def _draw_grid(self, painter: QPainter) -> None:
        if self._config is None or self._camera is None or not self._config.science.show_grid:
            return
        cam = self._camera
        spin = self._config.spin
        w, h = self.width(), self.height()
        painter.setPen(QPen(QColor(255, 255, 255, 18), 1.0))
        for radius in (3.0, 6.0, 10.0, 16.0, 24.0):
            path = QPainterPath()
            started = False
            for i in range(181):
                phi = 2.0 * math.pi * i / 180.0
                p = cam.world_to_screen(cam.ks_point(radius, math.pi / 2, phi, spin), spin, w, h)
                if p is None:
                    started = False
                    continue
                if not started:
                    path.moveTo(p[0], p[1])
                    started = True
                else:
                    path.lineTo(p[0], p[1])
            painter.drawPath(path)
        # Radial spokes.
        for i in range(12):
            phi = 2.0 * math.pi * i / 12.0
            a = cam.world_to_screen(cam.ks_point(3.0, math.pi / 2, phi, spin), spin, w, h)
            b = cam.world_to_screen(cam.ks_point(24.0, math.pi / 2, phi, spin), spin, w, h)
            if a and b:
                painter.drawLine(QPointF(*a), QPointF(*b))

        # Equatorial plane label.
        label = cam.world_to_screen(cam.ks_point(24.0, math.pi / 2, 0.0, spin), spin, w, h)
        if label:
            painter.setPen(QColor(theme.MUTED))
            painter.setFont(QFont(theme.FONT_MONO, 8))
            painter.drawText(QPointF(label[0] + 6, label[1] - 6), "EQUATORIAL PLANE")

    def _draw_shadow(self, painter: QPainter) -> None:
        if self._config is None or not self._config.science.show_shadow or not self._shadow_points:
            return
        if len(self._shadow_points) < 3:
            return
        path = QPainterPath()
        path.moveTo(*self._shadow_points[0])
        for p in self._shadow_points[1:]:
            path.lineTo(*p)
        path.closeSubpath()
        painter.setPen(QPen(QColor(theme.CYAN), 1.6))
        painter.setBrush(QColor(114, 214, 255, 16))
        painter.drawPath(path)

    def _draw_photon_ring(self, painter: QPainter) -> None:
        if self._config is None or not self._config.science.show_photon_ring:
            return
        if not self._photon_points:
            return
        painter.setPen(QPen(QColor(255, 198, 120, 200), 1.1, Qt.DashLine))
        path = QPainterPath()
        started = False
        for p in self._photon_points:
            if p is None:
                started = False
                continue
            if not started:
                path.moveTo(*p)
                started = True
            else:
                path.lineTo(*p)
        painter.drawPath(path)

    def _draw_isco(self, painter: QPainter) -> None:
        if self._config is None or self._camera is None or not self._config.science.show_isco:
            return
        cam = self._camera
        spin = self._config.spin
        radius = self._config.disk_inner
        w, h = self.width(), self.height()
        painter.setPen(QPen(QColor(244, 164, 95, 185), 1.3))
        path = QPainterPath()
        started = False
        for i in range(181):
            phi = 2.0 * math.pi * i / 180.0
            p = cam.world_to_screen(cam.ks_point(radius, math.pi / 2, phi, spin), spin, w, h)
            if p is None:
                started = False
                continue
            if not started:
                path.moveTo(*p)
                started = True
            else:
                path.lineTo(*p)
        painter.drawPath(path)

    def _draw_ray(self, painter: QPainter) -> None:
        if self._config is None or self._camera is None or self._ray is None:
            return
        cam = self._camera
        spin = self._config.spin
        w, h = self.width(), self.height()
        points = self._ray.points
        if points is None or len(points) < 2:
            return
        stride = max(1, len(points) // 900)
        path = QPainterPath()
        started = False
        screen_points: list[tuple[float, float]] = []
        for i in range(0, len(points), stride):
            p = cam.world_to_screen(points[i], spin, w, h)
            if p is None:
                started = False
                continue
            screen_points.append(p)
            if not started:
                path.moveTo(*p)
                started = True
            else:
                path.lineTo(*p)
        glow = QPen(QColor(114, 214, 255, 34), 6.0)
        painter.setPen(glow)
        painter.drawPath(path)
        painter.setPen(QPen(QColor(theme.CYAN), 1.7))
        painter.drawPath(path)
        if screen_points:
            painter.setBrush(QColor(theme.CYAN))
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(QPointF(*screen_points[-1]), 3.5, 3.5)
            painter.setBrush(Qt.NoBrush)

    def _draw_marker(self, painter: QPainter) -> None:
        if self._ray_pixel is None:
            return
        x, y = self._ray_pixel
        painter.setPen(QPen(QColor(theme.CYAN), 1.0))
        painter.drawEllipse(QPointF(x, y), 7.0, 7.0)
        painter.drawLine(QPointF(x - 12, y), QPointF(x - 3, y))
        painter.drawLine(QPointF(x + 3, y), QPointF(x + 12, y))
        painter.drawLine(QPointF(x, y - 12), QPointF(x, y - 3))
        painter.drawLine(QPointF(x, y + 3), QPointF(x, y + 12))

    def _draw_legend(self, painter: QPainter) -> None:
        if self._config is None:
            return
        items = []
        if self._config.science.show_shadow:
            items.append((theme.CYAN, "shadow boundary"))
        if self._config.science.show_photon_ring:
            items.append(("#ffc678", "photon ring"))
        if self._config.science.show_isco:
            items.append((theme.AMBER, "ISCO"))
        if self._ray is not None:
            items.append((theme.CYAN, "traced null geodesic"))
        if not items:
            return
        painter.setFont(QFont(theme.FONT_MONO, 8))
        x = 22
        y = self.height() - 26 - 16 * (len(items) - 1)
        for colour, text in items:
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(5, 7, 10, 170))
            painter.drawRoundedRect(QRectF(x - 8, y - 13, 190, 18), 5, 5)
            painter.setBrush(QColor(colour))
            painter.drawEllipse(QPointF(x + 1.0, float(y)), 3.0, 3.0)
            painter.setPen(QColor(theme.TEXT))
            painter.drawText(QPointF(x + 11, y), text)
            y += 16
