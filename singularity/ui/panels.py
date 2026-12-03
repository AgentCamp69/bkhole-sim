"""Control decks and the live physics readout."""

from __future__ import annotations

import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..config import QUALITY_ORDER, SimulationConfig, copy_config
from ..physics import disk as disk_physics
from ..physics import units
from ..presets import CAMERA_PRESETS, PRESETS, apply_camera_preset, apply_preset
from ..summary import build_summary
from . import theme
from .widgets import Divider, GlassPanel, InfoRow, ParamSlider, Segmented, field_label, hint_label


class ConfigPanel(GlassPanel):
    changed = Signal()

    def __init__(self, config: SimulationConfig, title: str, kicker: str) -> None:
        super().__init__(title, kicker)
        self._config = config
        self._updating = False
        self.enable_collapse()

    def _touch(self) -> None:
        if not self._updating:
            self.changed.emit()


class TargetPanel(ConfigPanel):
    def __init__(self, config: SimulationConfig) -> None:
        super().__init__(config, "Target", "01")
        self._config = config

        self.preset_combo = QComboBox()
        for key, p in PRESETS.items():
            self.preset_combo.addItem(f"{p.label}  ·  {p.subtitle}", key)
        self.preset_combo.currentIndexChanged.connect(self._preset_changed)
        self.add(self.preset_combo)

        self.description = QLabel()
        self.description.setObjectName("muted")
        self.description.setWordWrap(True)
        self.description.setMaximumHeight(64)
        self.add(self.description)

        self.add(Divider())
        self.add(field_label("Spacetime"))
        self.model = Segmented(
            [("kerr", "KERR"), ("schwarzschild", "SCHWARZSCHILD")],
            config.black_hole.model,
        )
        self.model.changed.connect(self._model_changed)
        self.add(self.model)

        self.mass = ParamSlider(
            "Mass", 1.0, 1.0e10, config.black_hole.mass_msun,
            log=True, formatter=units.format_mass,
        )
        self.mass.valueChanged.connect(self._mass_changed)
        self.add(self.mass)

        self.spin = ParamSlider(
            "Spin  a/M", 0.0, 0.999, config.black_hole.spin, decimals=3,
        )
        self.spin.valueChanged.connect(self._spin_changed)
        self.add(self.spin)

        self.prograde = Segmented(
            [("prograde", "PROGRADE"), ("retrograde", "RETROGRADE")],
            "prograde" if config.disk.prograde else "retrograde",
        )
        self.prograde.changed.connect(self._prograde_changed)
        self.add(self.prograde)

        self.add(Divider())
        head = QHBoxLayout()
        head.addWidget(field_label("Accretion disk"))
        head.addStretch(1)
        self.disk_toggle = QCheckBox("ENABLED")
        self.disk_toggle.setChecked(config.disk.enabled)
        self.disk_toggle.toggled.connect(self._disk_toggled)
        head.addWidget(self.disk_toggle)
        wrapper = QWidget()
        wrapper.setLayout(head)
        self.add(wrapper)

        self.outer = ParamSlider("Outer radius", 4.0, 40.0, config.disk.outer_radius, decimals=1, suffix=" M")
        self.outer.valueChanged.connect(self._outer_changed)
        self.add(self.outer)

        self.temperature = ParamSlider(
            "Peak temperature", 2000.0, 20000.0, config.disk.temperature,
            decimals=0, suffix=" K", log=True,
        )
        self.temperature.valueChanged.connect(self._temperature_changed)
        self.add(self.temperature)

        self.turbulence = ParamSlider("Turbulence", 0.0, 1.0, config.disk.turbulence, decimals=2)
        self.turbulence.valueChanged.connect(self._turbulence_changed)
        self.add(self.turbulence)

        self.brightness = ParamSlider("Brightness", 0.15, 4.0, config.disk.brightness, decimals=2)
        self.brightness.valueChanged.connect(self._brightness_changed)
        self.add(self.brightness)

        self.thickness = ParamSlider("Scale height H/r", 0.008, 0.12, config.disk.thickness, decimals=3)
        self.thickness.valueChanged.connect(self._thickness_changed)
        self.add(self.thickness)

        # Disk parameter sliders
        self.twist = ParamSlider("Twist", 0.0, 1.0, config.disk.twist, decimals=2)
        self.twist.valueChanged.connect(self._twist_changed)
        self.add(self.twist)

        self.detail = ParamSlider("Detail", 0.0, 1.0, config.disk.detail, decimals=2)
        self.detail.valueChanged.connect(self._detail_changed)
        self.add(self.detail)

        self.sharpness = ParamSlider("Sharpness", 1.0, 10.0, config.disk.sharpness, decimals=1)
        self.sharpness.valueChanged.connect(self._sharpness_changed)
        self.add(self.sharpness)

        self.rotation_speed = ParamSlider("Rotation speed", 0.5, 3.0, config.disk.rotation_speed, decimals=1)
        self.rotation_speed.valueChanged.connect(self._rotation_speed_changed)
        self.add(self.rotation_speed)

        self.asymmetry = ParamSlider("Asymmetry", 1.0, 3.0, config.disk.asymmetry, decimals=1)
        self.asymmetry.valueChanged.connect(self._asymmetry_changed)
        self.add(self.asymmetry)

        self.radshear = ParamSlider("Radial shear", 0.1, 3.0, config.disk.radial_shear, decimals=1)
        self.radshear.valueChanged.connect(self._radshear_changed)
        self.add(self.radshear)

        self.convection = ParamSlider("Convection speed", -3.0, 3.0, config.disk.convection_speed, decimals=1)
        self.convection.valueChanged.connect(self._convection_changed)
        self.add(self.convection)

        self.magnetization = ParamSlider("Magnetization", 0.0, 2.0, config.disk.magnetization, decimals=1)
        self.magnetization.valueChanged.connect(self._magnetization_changed)
        self.add(self.magnetization)

        self.framedrag = ParamSlider("Frame dragging", 0.1, 3.0, config.disk.frame_dragging, decimals=1)
        self.framedrag.valueChanged.connect(self._framedrag_changed)
        self.add(self.framedrag)

        self.coloffset = ParamSlider("Temp offset", -50, 50, config.disk.color_temperature_offset, decimals=0)
        self.coloffset.valueChanged.connect(self._coloffset_changed)
        self.add(self.coloffset)

        self.windspeed = ParamSlider("Wind speed", -3.0, 3.0, config.disk.wind_speed, decimals=1)
        self.windspeed.valueChanged.connect(self._windspeed_changed)
        self.add(self.windspeed)

        self.jetcoll = ParamSlider("Jet collimation", 0.01, 5.0, config.disk.jet_collimation, decimals=2)
        self.jetcoll.valueChanged.connect(self._jetcoll_changed)
        self.add(self.jetcoll)

        self.innercolor = ParamSlider("Inner color offset", -10, 10, config.disk.inner_disk_color_offset, decimals=1)
        self.innercolor.valueChanged.connect(self._innercolor_changed)
        self.add(self.innercolor)

        self.solidity = ParamSlider("Solidity", 0.01, 2.0, config.disk.solidity, decimals=2)
        self.solidity.valueChanged.connect(self._solidity_changed)
        self.add(self.solidity)

        self.edgebright = ParamSlider("Edge brightness", 0.0, 3.0, config.disk.edge_brightness, decimals=1)
        self.edgebright.valueChanged.connect(self._edgebright_changed)
        self.add(self.edgebright)

        self.centerdark = ParamSlider("Center darkening", 0.1, 3.0, config.disk.center_darkening, decimals=1)
        self.centerdark.valueChanged.connect(self._centerdark_changed)
        self.add(self.centerdark)

        self.spiralarm = ParamSlider("Spiral arm", 0.1, 3.0, config.disk.spiral_arm, decimals=1)
        self.spiralarm.valueChanged.connect(self._spiralarm_changed)
        self.add(self.spiralarm)

        self.refresh()

    # -- updates ----------------------------------------------------------

    def refresh(self) -> None:
        c = self._config
        self._updating = True
        try:
            index = self.preset_combo.findData(c.active_preset)
            if index >= 0:
                self.preset_combo.setCurrentIndex(index)
            preset = PRESETS.get(c.active_preset)
            if preset is not None:
                self.description.setText(preset.description)
            self.model.set_current(c.black_hole.model)
            self.mass.set_value(c.black_hole.mass_msun)
            self.spin.set_value(c.black_hole.spin)
            self.spin.setEnabled(c.black_hole.model == "kerr")
            self.prograde.set_current("prograde" if c.disk.prograde else "retrograde")
            self.disk_toggle.setChecked(c.disk.enabled)
            self.outer.set_value(c.disk.outer_radius)
            self.temperature.set_value(c.disk.temperature)
            self.turbulence.set_value(c.disk.turbulence)
            self.brightness.set_value(c.disk.brightness)
            self.thickness.set_value(c.disk.thickness)
            for widget in (self.outer, self.temperature, self.turbulence, self.brightness, self.thickness):
                widget.setEnabled(c.disk.enabled)
        finally:
            self._updating = False

    def _preset_changed(self, index: int) -> None:
        if self._updating or index < 0:
            return
        key = self.preset_combo.itemData(index)
        if not key:
            return
        copy_config(self._config, apply_preset(self._config, key))
        self.refresh()
        self.changed.emit()

    def _model_changed(self, key: str) -> None:
        if self._updating:
            return
        self._config.black_hole.model = key
        self.spin.setEnabled(key == "kerr")
        self._touch()

    def _mass_changed(self, value: float) -> None:
        if self._updating:
            return
        self._config.black_hole.mass_msun = value
        self._touch()

    def _spin_changed(self, value: float) -> None:
        if self._updating:
            return
        self._config.black_hole.spin = min(0.999, max(0.0, value))
        self._touch()

    def _prograde_changed(self, key: str) -> None:
        if self._updating:
            return
        prograde = key == "prograde"
        self._config.disk.prograde = prograde
        self._config.black_hole.prograde = prograde
        self._touch()

    def _disk_toggled(self, enabled: bool) -> None:
        if self._updating:
            return
        self._config.disk.enabled = enabled
        for widget in (self.outer, self.temperature, self.turbulence, self.brightness, self.thickness):
            widget.setEnabled(enabled)
        self._touch()

    def _outer_changed(self, value: float) -> None:
        if self._updating:
            return
        self._config.disk.outer_radius = value
        self._touch()

    def _temperature_changed(self, value: float) -> None:
        if self._updating:
            return
        self._config.disk.temperature = value
        self._touch()

    def _turbulence_changed(self, value: float) -> None:
        if self._updating:
            return
        self._config.disk.turbulence = value
        self._touch()

    def _brightness_changed(self, value: float) -> None:
        if self._updating:
            return
        self._config.disk.brightness = value
        self._touch()

    def _thickness_changed(self, value: float) -> None:
        if self._updating:
            return
        self._config.disk.thickness = value
        self._touch()
    def _twist_changed(self, value: float) -> None:
        if self._updating:
            return
        self._config.disk.twist = value
        self._touch()

    def _detail_changed(self, value: float) -> None:
        if self._updating:
            return
        self._config.disk.detail = value
        self._touch()

    def _sharpness_changed(self, value: float) -> None:
        if self._updating:
            return
        self._config.disk.sharpness = value
        self._touch()

    def _rotation_speed_changed(self, value: float) -> None:
        if self._updating:
            return
        self._config.disk.rotation_speed = value
        self._touch()

    def _asymmetry_changed(self, value: float) -> None:
        if self._updating:
            return
        self._config.disk.asymmetry = value
        self._touch()

    def _radshear_changed(self, value: float) -> None:
        if self._updating:
            return
        self._config.disk.radial_shear = value
        self._touch()

    def _convection_changed(self, value: float) -> None:
        if self._updating:
            return
        self._config.disk.convection_speed = value
        self._touch()

    def _magnetization_changed(self, value: float) -> None:
        if self._updating:
            return
        self._config.disk.magnetization = value
        self._touch()

    def _framedrag_changed(self, value: float) -> None:
        if self._updating:
            return
        self._config.disk.frame_dragging = value
        self._touch()

    def _coloffset_changed(self, value: float) -> None:
        if self._updating:
            return
        self._config.disk.color_temperature_offset = value
        self._touch()

    def _windspeed_changed(self, value: float) -> None:
        if self._updating:
            return
        self._config.disk.wind_speed = value
        self._touch()

    def _jetcoll_changed(self, value: float) -> None:
        if self._updating:
            return
        self._config.disk.jet_collimation = value
        self._touch()

    def _innercolor_changed(self, value: float) -> None:
        if self._updating:
            return
        self._config.disk.inner_disk_color_offset = value
        self._touch()

    def _solidity_changed(self, value: float) -> None:
        if self._updating:
            return
        self._config.disk.solidity = value
        self._touch()

    def _edgebright_changed(self, value: float) -> None:
        if self._updating:
            return
        self._config.disk.edge_brightness = value
        self._touch()

    def _centerdark_changed(self, value: float) -> None:
        if self._updating:
            return
        self._config.disk.center_darkening = value
        self._touch()

    def _spiralarm_changed(self, value: float) -> None:
        if self._updating:
            return
        self._config.disk.spiral_arm = value
        self._touch()


class CameraPanel(ConfigPanel):
    def __init__(self, config: SimulationConfig) -> None:
        super().__init__(config, "Camera & render", "02")

        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)
        self._camera_buttons: dict[str, QPushButton] = {}
        for i, (key, preset) in enumerate(CAMERA_PRESETS.items()):
            button = QPushButton(preset.label)
            button.setToolTip(preset.description)
            button.setCursor(Qt.PointingHandCursor)
            button.clicked.connect(lambda _=False, k=key: self._camera_preset(k))
            grid.addWidget(button, i // 3, i % 3)
            self._camera_buttons[key] = button
        wrapper = QWidget()
        wrapper.setLayout(grid)
        self.add(wrapper)

        self.distance = ParamSlider("Distance", 6.0, 120.0, config.camera.distance, decimals=1, suffix=" M")
        self.distance.valueChanged.connect(self._distance_changed)
        self.add(self.distance)

        self.inclination = ParamSlider("Inclination", 2.0, 178.0, config.camera.inclination, decimals=1, suffix="°")
        self.inclination.valueChanged.connect(self._inclination_changed)
        self.add(self.inclination)

        self.fov = ParamSlider("Field of view", 15.0, 90.0, config.camera.fov, decimals=1, suffix="°")
        self.fov.valueChanged.connect(self._fov_changed)
        self.add(self.fov)

        self.auto_orbit = QCheckBox("AUTO ORBIT")
        self.auto_orbit.setChecked(config.camera.auto_orbit)
        self.auto_orbit.toggled.connect(self._auto_orbit)
        self.add(self.auto_orbit)

        self.add(Divider())
        self.add(field_label("Quality"))
        self.quality = QComboBox()
        for key in QUALITY_ORDER:
            self.quality.addItem(key.upper(), key)
        self.quality.currentIndexChanged.connect(self._quality_changed)
        self.add(self.quality)

        self.exposure = ParamSlider("Exposure", -3.0, 3.0, config.render.exposure, decimals=2, suffix=" EV")
        self.exposure.valueChanged.connect(self._exposure_changed)
        self.add(self.exposure)

        self.bloom = ParamSlider("Bloom", 0.0, 1.5, config.render.bloom, decimals=2)
        self.bloom.valueChanged.connect(self._bloom_changed)
        self.add(self.bloom)

        self.vignette = ParamSlider("Vignette", 0.0, 1.0, config.render.vignette, decimals=2)
        self.vignette.valueChanged.connect(self._vignette_changed)
        self.add(self.vignette)

        self.add(Divider())
        self.add(field_label("Sky"))
        self.sky_toggle = QCheckBox("PROCEDURAL SKY")
        self.sky_toggle.setChecked(config.sky.enabled)
        self.sky_toggle.toggled.connect(self._sky_toggled)
        self.add(self.sky_toggle)

        self.stars = ParamSlider("Star brightness", 0.0, 3.0, config.sky.star_brightness, decimals=2)
        self.stars.valueChanged.connect(self._stars_changed)
        self.add(self.stars)

        self.nebula = ParamSlider("Nebula", 0.0, 2.0, config.sky.nebula, decimals=2)
        self.nebula.valueChanged.connect(self._nebula_changed)
        self.add(self.nebula)

        self.milky_way = ParamSlider("Milky Way", 0.0, 2.0, config.sky.milky_way, decimals=2)
        self.milky_way.valueChanged.connect(self._milky_way_changed)
        self.add(self.milky_way)

        self.refresh()

    def refresh(self) -> None:
        c = self._config
        self._updating = True
        try:
            self.distance.set_value(c.camera.distance)
            self.inclination.set_value(c.camera.inclination)
            self.fov.set_value(c.camera.fov)
            self.auto_orbit.setChecked(c.camera.auto_orbit)
            index = self.quality.findData(c.render.quality)
            if index >= 0:
                self.quality.setCurrentIndex(index)
            self.exposure.set_value(c.render.exposure)
            self.bloom.set_value(c.render.bloom)
            self.vignette.set_value(c.render.vignette)
            self.sky_toggle.setChecked(c.sky.enabled)
            self.stars.set_value(c.sky.star_brightness)
            self.nebula.set_value(c.sky.nebula)
            self.milky_way.set_value(c.sky.milky_way)
        finally:
            self._updating = False

    def _camera_preset(self, key: str) -> None:
        copy_config(self._config, apply_camera_preset(self._config, key))
        self.refresh()
        self.changed.emit()

    def _distance_changed(self, value: float) -> None:
        if not self._updating:
            self._config.camera.distance = value
            self._touch()

    def _inclination_changed(self, value: float) -> None:
        if not self._updating:
            self._config.camera.inclination = value
            self._touch()

    def _fov_changed(self, value: float) -> None:
        if not self._updating:
            self._config.camera.fov = value
            self._touch()

    def _auto_orbit(self, enabled: bool) -> None:
        if not self._updating:
            self._config.camera.auto_orbit = enabled
            self._touch()

    def _quality_changed(self, index: int) -> None:
        if self._updating or index < 0:
            return
        key = self.quality.itemData(index)
        if key:
            self._config.render.quality = key
            self._touch()

    def _exposure_changed(self, value: float) -> None:
        if not self._updating:
            self._config.render.exposure = value
            self._touch()

    def _bloom_changed(self, value: float) -> None:
        if not self._updating:
            self._config.render.bloom = value
            self._touch()

    def _vignette_changed(self, value: float) -> None:
        if not self._updating:
            self._config.render.vignette = value
            self._touch()

    def _sky_toggled(self, enabled: bool) -> None:
        if not self._updating:
            self._config.sky.enabled = enabled
            self._touch()

    def _stars_changed(self, value: float) -> None:
        if not self._updating:
            self._config.sky.star_brightness = value
            self._touch()

    def _nebula_changed(self, value: float) -> None:
        if not self._updating:
            self._config.sky.nebula = value
            self._touch()

    def _milky_way_changed(self, value: float) -> None:
        if not self._updating:
            self._config.sky.milky_way = value
            self._touch()


class PhysicsPanel(GlassPanel):
    """Compact instrument strip of derived physical quantities."""

    def __init__(self, config: SimulationConfig) -> None:
        super().__init__("Physics", "03")
        self._config = config
        self.cells: dict[str, tuple[QLabel, QLabel]] = {}
        definitions = [
            ("mass", "MASS"),
            ("distance", "DISTANCE"),
            ("rs", "SCHWARZSCHILD R"),
            ("horizon", "HORIZON r₊"),
            ("isco", "ISCO"),
            ("photon", "PHOTON ORBITS"),
            ("shadow", "SHADOW"),
            ("disk", "DISK"),
            ("temperature", "PEAK T"),
            ("period", "ISCO PERIOD"),
            ("efficiency", "EFFICIENCY"),
            ("camera", "OBSERVER"),
        ]
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(22)
        grid.setVerticalSpacing(8)
        for i, (key, label) in enumerate(definitions):
            cell = QWidget()
            col = QVBoxLayout(cell)
            col.setContentsMargins(0, 0, 0, 0)
            col.setSpacing(1)
            name = QLabel(label)
            name.setObjectName("monoMuted")
            value = QLabel("—")
            value.setObjectName("mono")
            value.setTextInteractionFlags(Qt.TextSelectableByMouse)
            col.addWidget(name)
            col.addWidget(value)
            grid.addWidget(cell, i // 4, i % 4)
            self.cells[key] = (name, value)
        wrapper = QWidget()
        wrapper.setLayout(grid)
        self.add(wrapper)
        self.footer = QLabel()
        self.footer.setObjectName("monoMuted")
        self.add(self.footer)
        self.refresh()

    def refresh(self, fps: float = 0.0) -> None:
        summary = build_summary(self._config, fps)
        for key, (_, value) in self.cells.items():
            if key in summary.values:
                value.setText(summary.values[key])
        s = summary.values
        self.footer.setText(f"{s['quality']}  ·  {s['fps']}  ·  {s['fov']} FOV")


class RayInspectorPanel(GlassPanel):
    closed = Signal()

    def __init__(self, config: SimulationConfig) -> None:
        super().__init__("Ray inspector", "04")
        self._config = config
        close = QPushButton("×")
        close.setObjectName("icon")
        close.setFixedSize(24, 22)
        close.clicked.connect(self._close)
        self.header.addWidget(close)
        self.rows: dict[str, InfoRow] = {}
        for key, label in [
            ("fate", "Fate"),
            ("impact", "Impact parameter"),
            ("deflection", "Deflection"),
            ("closest", "Closest approach"),
            ("windings", "Half-orbits"),
            ("steps", "Integration steps"),
            ("hit", "Disk intersection"),
            ("g", "Frequency ratio g"),
            ("tobs", "Observed T"),
        ]:
            row = InfoRow(label)
            self.rows[key] = row
            self.add(row)
        self.hide()

    def _close(self) -> None:
        self.hide()
        self.closed.emit()

    def set_trace(self, trace, pixel, config: SimulationConfig | None = None) -> None:
        if trace is None:
            self.hide()
            return
        if config is not None:
            self._config = config
        c = self._config
        fate_labels = {
            "captured": "CAPTURED BY HORIZON",
            "escaped": "ESCAPED TO SKY",
            "budget": "STEP BUDGET EXHAUSTED",
        }
        fate = fate_labels.get(trace.fate, trace.fate.upper())
        if trace.disk_hit is not None:
            fate = "INTERSECTED THE DISK"
        self.rows["fate"].set_value(fate, theme.CYAN if trace.fate == "escaped" else theme.AMBER_HOT)
        b = trace.angular_momentum
        if not math.isfinite(b):
            b = trace.meta.get("impact_parameter", float("nan"))
        self.rows["impact"].set_value(f"{abs(b):.3f} M")
        if math.isfinite(trace.deflection):
            self.rows["deflection"].set_value(f"{math.degrees(trace.deflection):.2f}°")
        else:
            self.rows["deflection"].set_value("—")
        self.rows["closest"].set_value(f"{trace.closest_radius:.3f} M")
        self.rows["windings"].set_value(f"{trace.windings:.2f}")
        self.rows["steps"].set_value(f"{trace.steps:,}")
        hit = trace.disk_hit
        if hit is not None:
            self.rows["hit"].set_value(f"r = {hit.radius:.3f} M")
            self.rows["g"].set_value(f"{hit.g:.3f}")
            try:
                t_emit = disk_physics.normalized_temperature(
                    hit.radius, c.disk_inner, c.disk.temperature
                )
                self.rows["tobs"].set_value(f"{t_emit * hit.g:,.0f} K")
            except Exception:
                self.rows["tobs"].set_value("—")
        else:
            for key in ("hit", "g", "tobs"):
                self.rows[key].set_value("—")
        self.show()
        self.raise_()
