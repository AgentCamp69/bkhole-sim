"""Application state and quality presets.

The dataclasses here are the single source of truth for the simulation.  They
are intentionally plain: the UI mutates them, the renderer reads them, and they
can be serialised to JSON without any Qt or OpenGL involvement.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from .physics import kerr

QUALITY_ORDER = ("low", "medium", "high", "ultra", "insane")


@dataclass(frozen=True)
class QualityPreset:
    """Render quality knobs that trade speed for accuracy."""

    key: str
    label: str
    render_scale: float
    supersample: float
    max_steps: int
    step_scale: float
    escape_radius: float
    noise_octaves: int
    bloom_levels: int
    fxaa: bool
    description: str

    @property
    def effective_scale(self) -> float:
        return self.render_scale * self.supersample


QUALITY_PRESETS: dict[str, QualityPreset] = {
    "low": QualityPreset(
        key="low",
        label="Low",
        render_scale=0.55,
        supersample=1.0,
        max_steps=200,
        step_scale=0.05,
        escape_radius=70.0,
        noise_octaves=3,
        bloom_levels=4,
        fxaa=True,
        description="Integrated laptop graphics. Lighter lensing and noise detail.",
    ),
    "medium": QualityPreset(
        key="medium",
        label="Medium",
        render_scale=0.75,
        supersample=1.0,
        max_steps=300,
        step_scale=0.04,
        escape_radius=90.0,
        noise_octaves=4,
        bloom_levels=5,
        fxaa=True,
        description="Balanced real-time preset for mainstream GPUs.",
    ),
    "high": QualityPreset(
        key="high",
        label="High",
        render_scale=1.0,
        supersample=1.0,
        max_steps=440,
        step_scale=0.032,
        escape_radius=120.0,
        noise_octaves=5,
        bloom_levels=6,
        fxaa=True,
        description="Native resolution with a long geodesic budget.",
    ),
    "performance": QualityPreset(
        key="performance",
        label="Performance",
        render_scale=0.85,
        supersample=1.0,
        max_steps=300,
        step_scale=0.04,
        escape_radius=90.0,
        noise_octaves=3,
        bloom_levels=4,
        fxaa=True,
        description="Optimized for real-time performance at 60 FPS.",
    ),
    "ultra": QualityPreset(
        key="ultra",
        label="Ultra",
        render_scale=1.0,
        supersample=1.35,
        max_steps=620,
        step_scale=0.026,
        escape_radius=150.0,
        noise_octaves=6,
        bloom_levels=6,
        fxaa=False,
        description="Supersampled rays and finer integration.",
    ),
    "insane": QualityPreset(
        key="insane",
        label="Insane",
        render_scale=1.0,
        supersample=1.8,
        max_steps=900,
        step_scale=0.020,
        escape_radius=180.0,
        noise_octaves=7,
        bloom_levels=7,
        fxaa=False,
        description="Reference-quality stills. Expect low frame rates.",
    ),
}


def quality_preset(key: str) -> QualityPreset:
    try:
        return QUALITY_PRESETS[key]
    except KeyError:
        raise ValueError(f"unknown quality preset {key!r}") from None


@dataclass
class BlackHoleSettings:
    model: str = "kerr"  # "kerr" | "schwarzschild"
    mass_msun: float = 4.297e6
    spin: float = 0.94
    prograde: bool = True

    def validate(self) -> None:
        if self.model not in ("kerr", "schwarzschild"):
            raise ValueError("model must be 'kerr' or 'schwarzschild'")
        if not math.isfinite(self.mass_msun) or self.mass_msun <= 0:
            raise ValueError("mass must be positive")
        kerr.validate_spin(self.spin)

    @property
    def effective_spin(self) -> float:
        return 0.0 if self.model == "schwarzschild" else self.spin


@dataclass
class DiskSettings:
    enabled: bool = True
    inner_radius: float = 0.0  # 0 = automatic (ISCO)
    outer_radius: float = 19.0
    temperature: float = 7200.0  # peak colour temperature, kelvin
    brightness: float = 1.0
    turbulence: float = 0.75
    opacity: float = 1.0
    thickness: float = 0.03  # scale height H/r of the emitting slab
    glow: float = 0.45
    time_scale: float = 1.0
    prograde: bool = True
    twist: float = 0.0  # azimuthal twist of turbulence pattern [0, 1]
    detail: float = 0.5  # fine detail amount [0=coarse, 1=fine]
    sharpness: float = 1.0  # disk edge sharpness [1=standard, >1=sharper]
    rotation_speed: float = 1.0  # disk rotation speed multiplier [0.5=slow, 1.5=fast]
    asymmetry: float = 1.0  # Doppler beaming asymmetry [1=standard, >1=brighter approaching side]
    radial_shear: float = 1.0  # radial vs azimuthal turbulence shear [1=isotropic, >1=more radial]
    convection_speed: float = 0.0  # convection motion speed [0=none, >0=with convection]
    magnetization: float = 1.0  # magnetic field ordering [0=random, 1=ordered, <1=weaker]
    frame_dragging: float = 1.0  # science overlay frame dragging intensity [0=off, 1=standard, >1=enhanced]
    color_temperature_offset: float = 0.0  # temperature offset [K], positive=hotter, negative=cooler
    wind_speed: float = 0.0  # disk wind speed [0=none, >0=outflow]
    jet_collimation: float = 1.0  # jet collimation degree [1=standard, >1=more collimated, 0=wide]
    inner_disk_color_offset: float = 0.0  # inner disk color offset [0=standard, >0=hotter, <0=cooler]
    solidity: float = 1.0  # disk solidity [0=transparent, 1=opaque, >1=overlapping]
    edge_brightness: float = 1.0  # disk edge brightness [0=faint, 1=standard, >1=enhanced]
    center_darkening: float = 1.0  # center darkening [1=standard, >1=darker center, <1=brighter center]
    spiral_arm: float = 1.0  # spiral arm prominence [1=standard, >1=more pronounced, 0=none]
    spiral_arm: float = 1.0  # spiral arm prominence [1=standard, >1=more pronounced, 0=none]
    center_darkening: float = 1.0  # center darkening [1=standard, >1=darker center, <1=brighter center]
    spiral_arm: float = 1.0  # spiral arm prominence [1=standard, >1=more pronounced, 0=none]
    edge_brightness: float = 1.0  # disk edge brightness [0=faint, 1=standard, >1=enhanced]
    center_darkening: float = 1.0  # center darkening [1=standard, >1=darker center, <1=brighter center]
    spiral_arm: float = 1.0  # spiral arm prominence [1=standard, >1=more pronounced, 0=none]
    solidity: float = 1.0  # disk solidity [0=transparent, 1=opaque, >1=overlapping]
    edge_brightness: float = 1.0  # disk edge brightness [0=faint, 1=standard, >1=enhanced]
    center_darkening: float = 1.0  # center darkening [1=standard, >1=darker center, <1=brighter center]
    spiral_arm: float = 1.0  # spiral arm prominence [1=standard, >1=more pronounced, 0=none]

    def validate(self) -> None:
        if self.outer_radius <= 0:
            raise ValueError("disk outer radius must be positive")
        if self.inner_radius < 0:
            raise ValueError("disk inner radius cannot be negative")
        if self.inner_radius and self.inner_radius >= self.outer_radius:
            raise ValueError("disk inner radius must be smaller than outer radius")
        if self.temperature <= 0:
            raise ValueError("disk temperature must be positive")
        if min(self.brightness, self.turbulence, self.opacity, self.glow) < 0:
            raise ValueError("disk intensities cannot be negative")
        if not 0.004 <= self.thickness <= 0.5:
            raise ValueError("disk thickness must be in [0.004, 0.5]")
        if not 0.0 <= self.twist <= 1.0:
            raise ValueError("disk twist must be in [0.0, 1.0]")
        if not 0.0 <= self.detail <= 1.0:
            raise ValueError("disk detail must be in [0.0, 1.0]")
        if not 1.0 <= self.sharpness <= 10.0:
            raise ValueError("disk sharpness must be in [1.0, 10.0]")
        if not 0.5 <= self.rotation_speed <= 3.0:
            raise ValueError("disk rotation_speed must be in [0.5, 3.0]")
        if not 1.0 <= self.asymmetry <= 3.0:
            raise ValueError("disk asymmetry must be in [1.0, 3.0]")
        if not 0.1 <= self.radial_shear <= 3.0:
            raise ValueError("disk radial_shear must be in [0.1, 3.0]")
        if not -3.0 <= self.convection_speed <= 3.0:
            raise ValueError("disk convection_speed must be in [-3.0, 3.0]")
        if not 0.0 <= self.magnetization <= 2.0:
            raise ValueError("disk magnetization must be in [0.0, 2.0]")
        if not 0.1 <= self.frame_dragging <= 3.0:
            raise ValueError("disk frame_dragging must be in [0.1, 3.0]")
        if not -50.0 <= self.color_temperature_offset <= 50.0:
            raise ValueError("disk color_temperature_offset must be in [-50, 50]")
        if not -3.0 <= self.wind_speed <= 3.0:
            raise ValueError("disk wind_speed must be in [-3.0, 3.0]")
        if not 0.01 <= self.jet_collimation <= 5.0:
            raise ValueError("disk jet_collimation must be in [0.01, 5.0]")
        if not -10.0 <= self.inner_disk_color_offset <= 10.0:
            raise ValueError("disk inner_disk_color_offset must be in [-10, 10]")
        if not 0.01 <= self.solidity <= 2.0:
            raise ValueError("disk solidity must be in [0.01, 2.0]")
        if not 0.0 <= self.edge_brightness <= 3.0:
            raise ValueError("disk edge_brightness must be in [0.0, 3.0]")
        if not 0.1 <= self.center_darkening <= 3.0:
            raise ValueError("disk center_darkening must be in [0.1, 3.0]")
        if not 0.1 <= self.spiral_arm <= 3.0:
            raise ValueError("disk spiral_arm must be in [0.1, 3.0]")


@dataclass
class SkySettings:
    enabled: bool = True
    star_density: float = 1.0
    star_brightness: float = 1.0
    nebula: float = 0.55
    milky_way: float = 0.7


@dataclass
class CameraSettings:
    distance: float = 27.0
    inclination: float = 82.0
    azimuth: float = 24.0
    fov: float = 42.0
    yaw: float = 0.0
    pitch: float = 0.0
    auto_orbit: bool = False
    orbit_speed: float = 0.9  # degrees per second
    fly_mode: bool = False
    fly_speed: float = 0.5

    def validate(self) -> None:
        if self.distance <= 3.5:
            raise ValueError("camera must stay outside the photon sphere")
        if not 0.0 < self.inclination < 180.0:
            raise ValueError("inclination must be in (0, 180) degrees")
        if not 5.0 <= self.fov <= 110.0:
            raise ValueError("field of view must be in [5, 110] degrees")


@dataclass
class RenderSettings:
    quality: str = "high"
    exposure: float = 1.5
    bloom: float = 0.28
    bloom_threshold: float = 1.15
    vignette: float = 0.32
    grain: float = 0.018
    chromatic_aberration: float = 0.55

    def validate(self) -> None:
        quality_preset(self.quality)
        if not -6.0 <= self.exposure <= 6.0:
            raise ValueError("exposure must be in [-6, 6] stops")
        if min(self.bloom, self.vignette, self.grain) < 0:
            raise ValueError("post-processing strengths cannot be negative")


@dataclass
class ScienceSettings:
    enabled: bool = False
    show_shadow: bool = True
    show_photon_ring: bool = True
    show_isco: bool = True
    show_grid: bool = False
    show_frame_dragging: bool = False


@dataclass
class SimulationConfig:
    black_hole: BlackHoleSettings = field(default_factory=BlackHoleSettings)
    disk: DiskSettings = field(default_factory=DiskSettings)
    sky: SkySettings = field(default_factory=SkySettings)
    camera: CameraSettings = field(default_factory=CameraSettings)
    render: RenderSettings = field(default_factory=RenderSettings)
    science: ScienceSettings = field(default_factory=ScienceSettings)
    show_ui: bool = True
    active_preset: str = "sgr_a"

    def validate(self) -> None:
        self.black_hole.validate()
        self.disk.validate()
        self.camera.validate()
        self.render.validate()

    @property
    def quality(self) -> QualityPreset:
        return quality_preset(self.render.quality)

    @property
    def spin(self) -> float:
        return self.black_hole.effective_spin

    @property
    def disk_inner(self) -> float:
        """Inner disk radius in gravitational radii (defaults to the ISCO)."""
        if self.disk.inner_radius > 0:
            return self.disk.inner_radius
        return kerr.isco_radius(self.spin, 1.0, self.disk.prograde)

    def copy(self) -> "SimulationConfig":
        return SimulationConfig.from_dict(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SimulationConfig":
        cfg = cls()
        for f in fields(cls):
            if f.name not in data:
                continue
            value = data[f.name]
            current = getattr(cfg, f.name)
            if hasattr(current, "__dataclass_fields__"):
                section_cls = type(current)
                names = {sub.name for sub in fields(section_cls)}
                setattr(cfg, f.name, section_cls(**{k: v for k, v in value.items() if k in names}))
            else:
                setattr(cfg, f.name, value)
        cfg.validate()
        return cfg

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "SimulationConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("settings file must contain a JSON object")
        return cls.from_dict(data)

    def with_quality(self, key: str) -> "SimulationConfig":
        quality_preset(key)
        out = self.copy()
        out.render.quality = key
        return out

    def with_preset(self, name: str) -> "SimulationConfig":
        from .presets import apply_preset

        return apply_preset(self, name)


def copy_config(target: "SimulationConfig", source: "SimulationConfig") -> None:
    """Copy every section of ``source`` into ``target`` in place.

    The UI keeps one long-lived config object so that every panel and the
    renderer see the same state; presets replace the section objects rather
    than the container.
    """
    for f in fields(SimulationConfig):
        setattr(target, f.name, getattr(source, f.name))


def default_config_path() -> Path:
    """Per-user settings location following the XDG convention."""
    import os

    base = os.environ.get("XDG_CONFIG_HOME")
    root = Path(base) if base else Path.home() / ".config"
    return root / "singularity" / "settings.json"
