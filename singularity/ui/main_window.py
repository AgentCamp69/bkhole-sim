"""Main application window and the floating cinematic HUD."""

from __future__ import annotations

import datetime
import math
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..config import SimulationConfig, copy_config, default_config_path
from ..presets import PRESETS, apply_camera_preset, apply_preset
from . import theme
from .overlay import ScienceOverlay
from .panels import CameraPanel, PhysicsPanel, RayInspectorPanel, TargetPanel
from .viewport import GLViewport
from .widgets import Toast


class TopBar(QFrame):
    def __init__(self, window: "MainWindow") -> None:
        super().__init__(window.stage)
        self.setObjectName("topbar")
        self._window = window
        layout = QHBoxLayout(self)
        layout.setContentsMargins(24, 16, 24, 16)
        layout.setSpacing(14)

        title_box = QVBoxLayout()
        title_box.setSpacing(0)
        self.title = QLabel("SINGULARITY")
        self.title.setObjectName("title")
        self.subtitle = QLabel()
        self.subtitle.setObjectName("subtitle")
        title_box.addWidget(self.title)
        title_box.addWidget(self.subtitle)
        layout.addLayout(title_box)
        layout.addStretch(1)

        self.fps = QLabel("—")
        self.fps.setObjectName("monoMuted")
        layout.addWidget(self.fps)
        layout.addSpacing(8)

        self.science = QPushButton("SCIENCE")
        self.science.setCheckable(True)
        self.science.setToolTip("Overlay the shadow, photon ring, ISCO and click-to-trace")
        self.science.toggled.connect(window.toggle_science)
        layout.addWidget(self.science)

        self.still = QPushButton("STILL")
        self.still.setToolTip("Render a 2× still with the current settings")
        self.still.clicked.connect(window.render_still)
        layout.addWidget(self.still)

        self.shot = QPushButton("SHOT")
        self.shot.setToolTip("Save the current frame (S)")
        self.shot.clicked.connect(window.save_screenshot)
        layout.addWidget(self.shot)

        self.full = QPushButton("FULL")
        self.full.setToolTip("Toggle fullscreen (F)")
        self.full.clicked.connect(window.toggle_fullscreen)
        layout.addWidget(self.full)

        self.hide = QPushButton("HIDE")
        self.hide.setToolTip("Hide the interface (H)")
        self.hide.clicked.connect(window.toggle_ui)
        layout.addWidget(self.hide)


class MainWindow(QMainWindow):
    def __init__(self, config: SimulationConfig | None = None) -> None:
        super().__init__()
        self.config = config or SimulationConfig()
        self.setWindowTitle("SINGULARITY — general-relativistic black hole")
        self.resize(1440, 900)
        self.setMinimumSize(1180, 760)

        self.stage = QWidget(self)
        self.stage.setStyleSheet(f"background: {theme.BG};")
        self.setCentralWidget(self.stage)

        self.viewport = GLViewport(self.config, self.stage)
        self.overlay = ScienceOverlay(self.stage)
        self.overlay.set_context(self.config, self.viewport.camera)
        self.overlay.set_enabled(False)

        self.topbar = TopBar(self)
        self.target = TargetPanel(self.config)
        self.camera_panel = CameraPanel(self.config)
        self.physics = PhysicsPanel(self.config)
        self.physics.setParent(self.stage)
        self.ray_panel = RayInspectorPanel(self.config)
        self.ray_panel.setParent(self.stage)
        self.toast = Toast(self.stage)

        self.left_scroll = self._scroller(self.target)
        self.right_scroll = self._scroller(self.camera_panel)

        self._ui_visible = True
        self._frames = 0
        self._last_stats_refresh = 0.0

        self.target.changed.connect(self._target_changed)
        self.camera_panel.changed.connect(self._camera_panel_changed)
        self.viewport.cameraChanged.connect(self._camera_changed)
        self.viewport.statsChanged.connect(self._stats_changed)
        self.viewport.rayInspected.connect(self._ray_inspected)
        self.viewport.errorOccurred.connect(self._gl_error)
        self.ray_panel.closed.connect(self._clear_ray)

        self._install_shortcuts()
        self._refresh_all()
        self.viewport.reset_animation()
        QTimer.singleShot(80, self._initial_message)

    # -- construction helpers --------------------------------------------

    def _scroller(self, widget: QWidget) -> QScrollArea:
        area = QScrollArea(self.stage)
        area.setFrameShape(QFrame.NoFrame)
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        area.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        area.viewport().setAutoFillBackground(False)
        area.viewport().setStyleSheet("background: transparent;")
        container = QWidget()
        container.setStyleSheet("background: transparent;")
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 4, 0)
        layout.setSpacing(0)
        layout.addWidget(widget)
        layout.addStretch(1)
        area.setWidget(container)
        area.hide()
        return area

    def _install_shortcuts(self) -> None:
        def add(seq: str, callback) -> None:
            shortcut = QShortcut(QKeySequence(seq), self)
            shortcut.setContext(Qt.ApplicationShortcut)
            shortcut.activated.connect(callback)

        add("H", self.toggle_ui)
        add("S", self.save_screenshot)
        add("F", self.toggle_fullscreen)
        add("R", self.reset_view)
        add("Space", self.toggle_pause)
        add("Escape", self._escape)
        for i, quality in enumerate(("low", "medium", "high", "ultra", "insane"), start=1):
            add(str(i), lambda q=quality: self.set_quality(q))

    # -- layout -----------------------------------------------------------

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._layout_widgets()

    def _layout_widgets(self) -> None:
        rect = self.stage.rect()
        w, h = rect.width(), rect.height()
        self.viewport.setGeometry(rect)
        self.overlay.setGeometry(rect)
        self.topbar.setGeometry(0, 0, w, 76)

        margin = 20
        top = 86
        left_w = min(348, max(316, int(w * 0.24)))
        right_w = min(334, max(304, int(w * 0.23)))

        self.physics.adjustSize()
        physics_h = self.physics.sizeHint().height()
        bottom_h = physics_h + margin + 10
        self.physics.setFixedWidth(min(w - 2 * margin, 940))
        self.physics.move(margin, h - physics_h - margin)

        left_h = max(200, h - top - bottom_h)
        self.left_scroll.setGeometry(margin, top, left_w, left_h)
        self.target.setFixedWidth(left_w - 8)

        right_top = top
        right_bottom = margin
        if self.ray_panel.isVisible():
            self.ray_panel.adjustSize()
            ray_h = self.ray_panel.sizeHint().height()
            self.ray_panel.setFixedWidth(right_w)
            self.ray_panel.move(w - right_w - margin, h - ray_h - margin)
            right_bottom = ray_h + margin + 10
        right_h = max(220, h - right_top - right_bottom)
        self.right_scroll.setGeometry(w - right_w - margin, right_top, right_w, right_h)
        self.camera_panel.setFixedWidth(right_w - 8)

        if self._ui_visible:
            self.left_scroll.show()
            self.right_scroll.show()
            self.physics.show()
            if self.ray_panel.isVisible():
                self.ray_panel.show()
        self.toast._reposition()
        self.overlay.update()

    # -- state ------------------------------------------------------------

    def _refresh_all(self) -> None:
        self.target.refresh()
        self.camera_panel.refresh()
        self.physics.refresh()
        self._update_header()
        self.overlay.set_context(self.config, self.viewport.camera)
        self.overlay.update()

    def _target_changed(self) -> None:
        self.camera_panel.refresh()
        self.physics.refresh()
        self._update_header()
        self.overlay.set_context(self.config, self.viewport.camera)
        self.overlay.update()

    def _camera_panel_changed(self) -> None:
        self.physics.refresh()
        self._update_header()
        self.overlay.set_context(self.config, self.viewport.camera)
        self.overlay.update()

    def _camera_changed(self) -> None:
        self.overlay.set_context(self.config, self.viewport.camera)
        self.overlay.update()
        if self.config.science.enabled:
            self._schedule_physics()

    def _schedule_physics(self) -> None:
        now = datetime.datetime.now().timestamp()
        if now - self._last_stats_refresh < 0.15:
            return
        self._last_stats_refresh = now
        self.physics.refresh(self.viewport._fps)

    def _stats_changed(self, stats, fps: float) -> None:
        self.topbar.fps.setText(f"{fps:5.1f} FPS")
        self.physics.refresh(fps)
        self._update_header()

    def _update_header(self) -> None:
        c = self.config
        preset = PRESETS.get(c.active_preset)
        name = preset.label if preset else "Custom"
        model = "SCHWARZSCHILD" if c.black_hole.model == "schwarzschild" else "KERR"
        spin = f"a = {c.spin:.3f}" if c.black_hole.model == "kerr" else "a = 0"
        self.topbar.subtitle.setText(
            f"{name.upper()}   ·   {model}   ·   {spin}   ·   {c.render.quality.upper()}"
        )

    def _gl_error(self, message: str) -> None:
        self.toast.show_message(f"OpenGL error: {message[:120]}", 6000)

    def _initial_message(self) -> None:
        self.toast.show_message("Drag to orbit · wheel to zoom · H hides the interface", 4200)

    # -- actions ----------------------------------------------------------

    def toggle_science(self, enabled: bool) -> None:
        self.config.science.enabled = enabled
        self.overlay.set_enabled(enabled)
        self.overlay.set_context(self.config, self.viewport.camera)
        self.science_state_changed(enabled)
        if not enabled:
            self._clear_ray()
        self.toast.show_message(
            "Science mode: click a pixel to trace its null geodesic" if enabled else "Science overlay off",
            2400,
        )
        self._relayout()

    def science_state_changed(self, enabled: bool) -> None:
        self.topbar.science.setChecked(enabled)

    def _clear_ray(self) -> None:
        self.ray_panel.hide()
        self.overlay.set_ray(None, None)
        self._relayout()

    def _ray_inspected(self, trace, pixel) -> None:
        self.ray_panel.set_trace(trace, pixel, self.config)
        self.overlay.set_ray(trace, pixel)
        if trace is None:
            self.ray_panel.hide()
        self._relayout()

    def save_screenshot(self) -> None:
        directory = self._pictures_dir()
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = directory / f"singularity_{stamp}.png"
        try:
            self.viewport.screenshot(path)
        except Exception as exc:
            self.toast.show_message(f"Screenshot failed: {exc}", 4000)
            return
        self.toast.show_message(f"Saved {path}", 3200)

    def render_still(self) -> None:
        width = min(3840, max(1280, self.viewport.width() * 2))
        height = round(width * self.viewport.height() / max(self.viewport.width(), 1))
        directory = self._pictures_dir()
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = directory / f"singularity_still_{stamp}.png"
        self.viewport.setCursor(Qt.WaitCursor)
        QApplication.processEvents()
        try:
            self.viewport.render_still(path, width, height)
        except Exception as exc:
            self.toast.show_message(f"Still render failed: {exc}", 5000)
        else:
            self.toast.show_message(f"Rendered {width}×{height} → {path}", 3600)
        finally:
            self.viewport.unsetCursor()

    def _pictures_dir(self) -> Path:
        try:
            from PySide6.QtCore import QStandardPaths

            base = QStandardPaths.writableLocation(QStandardPaths.PicturesLocation)
        except Exception:
            base = ""
        directory = Path(base) if base else Path.home() / "Pictures"
        directory = directory / "Singularity"
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
            self.topbar.full.setText("FULL")
        else:
            self.showFullScreen()
            self.topbar.full.setText("WINDOW")

    def toggle_ui(self) -> None:
        self._ui_visible = not self._ui_visible
        for widget in (self.topbar, self.left_scroll, self.right_scroll, self.physics):
            widget.setVisible(self._ui_visible)
        if self.ray_panel.isVisible():
            self.ray_panel.setVisible(self._ui_visible)
        if self._ui_visible:
            self._relayout()
        self.viewport.setFocus()

    def toggle_pause(self) -> None:
        self.viewport.set_paused(not self.viewport.paused)
        self.toast.show_message("Paused" if self.viewport.paused else "Running", 1400)

    def reset_view(self) -> None:
        preset = PRESETS.get(self.config.active_preset)
        if preset is not None:
            self.config.camera.distance = preset.camera_distance
            self.config.camera.inclination = preset.inclination
            self.config.camera.azimuth = 24.0 if preset.key != "m87" else 0.0
        self.config.camera.yaw = 0.0
        self.config.camera.pitch = 0.0
        self.config.camera.auto_orbit = False
        self._refresh_all()
        self.viewport.reset_animation()
        self.toast.show_message("View reset", 1600)

    def set_quality(self, key: str) -> None:
        if key not in ("low", "medium", "high", "ultra", "insane"):
            return
        self.config.render.quality = key
        self.camera_panel.refresh()
        self.physics.refresh()
        self._update_header()
        self.toast.show_message(f"Quality: {key.upper()}", 1400)

    def _escape(self) -> None:
        if self.isFullScreen():
            self.toggle_fullscreen()
        elif self.config.science.enabled:
            self.toggle_science(False)

    def _relayout(self) -> None:
        self._layout_widgets()

    # -- close ------------------------------------------------------------

    def closeEvent(self, event) -> None:  # noqa: N802
        try:
            self.config.save(default_config_path())
        except Exception:
            pass
        self.viewport.shutdown()
        super().closeEvent(event)


def load_config() -> SimulationConfig:
    path = default_config_path()
    if path.exists():
        try:
            return SimulationConfig.load(path)
        except Exception:
            pass
    config = SimulationConfig()
    config = apply_preset(config, "sgr_a")
    config.render.exposure = 1.5
    return config
