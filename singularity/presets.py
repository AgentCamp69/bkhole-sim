"""Documented astrophysical presets and camera framings.

Masses and inclinations follow published values where a measurement exists.
Spin is often poorly constrained; values marked *illustrative* are chosen to
show a physically allowed configuration, not as a measurement claim.  The disk
temperature is the peak *colour* temperature used by the renderer; the physical
thin-disk temperature for a given mass and accretion rate is reported separately
in the science panel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .config import SimulationConfig


@dataclass(frozen=True)
class AstrophysicalPreset:
    key: str
    label: str
    subtitle: str
    description: str
    mass_msun: float
    spin: float
    distance_kpc: float | None
    inclination: float
    camera_distance: float
    disk_outer: float
    disk_temperature: float
    sky: str
    spin_note: str = ""


PRESETS: dict[str, AstrophysicalPreset] = {
    "sgr_a": AstrophysicalPreset(
        key="sgr_a",
        label="Sagittarius A*",
        subtitle="The Milky Way's black hole",
        description=(
            "The EHT target at the Galactic Centre. 4.3 million solar masses at 8.3 kpc; "
            "its shadow spans about 52 µas.  The accretion flow is hot and geometrically "
            "thick in reality — the thin disk here is a visual reconstruction of its "
            "gravitational lensing."
        ),
        mass_msun=4.297e6,
        spin=0.94,
        distance_kpc=8.277,
        inclination=82.0,
        camera_distance=26.0,
        disk_outer=19.0,
        disk_temperature=7600.0,
        sky="galactic",
        spin_note="Spin is not tightly constrained; 0.94 is illustrative.",
    ),
    "m87": AstrophysicalPreset(
        key="m87",
        label="M87*",
        subtitle="The first imaged black hole",
        description=(
            "The 6.5-billion-solar-mass black hole in Virgo.  The EHT ring is produced by "
            "optically thin, synchrotron-emitting plasma; this preset places a thin disk "
            "nearly face-on to show the circular shadow and the lensed far side."
        ),
        mass_msun=6.5e9,
        spin=0.90,
        distance_kpc=16_800.0,
        inclination=22.0,
        camera_distance=30.0,
        disk_outer=22.0,
        disk_temperature=6900.0,
        sky="deep",
        spin_note="Spin is model-dependent; 0.90 is illustrative.",
    ),
    "gargantua": AstrophysicalPreset(
        key="gargantua",
        label="Gargantua",
        subtitle="Near-extremal spin, edge-on",
        description=(
            "A 100-million-solar-mass, near-extremal Kerr hole seen almost exactly edge-on. "
            "The ISCO sits at ~1.2 M, so the disk hugs the horizon and the secondary image "
            "wraps over and under the shadow."
        ),
        mass_msun=1.0e8,
        spin=0.999,
        distance_kpc=None,
        inclination=88.0,
        camera_distance=24.0,
        disk_outer=20.0,
        disk_temperature=6400.0,
        sky="cinematic",
        spin_note="Cinematic configuration at the physical spin limit (a = 0.999).",
    ),
    "cygnus": AstrophysicalPreset(
        key="cygnus",
        label="Cygnus X-1",
        subtitle="A stellar-mass black hole",
        description=(
            "The first black hole candidate, 21 solar masses at about 2.2 kpc.  Its "
            "spin is measured to be near-extremal; the soft X-ray disk is viewed at a "
            "moderate inclination."
        ),
        mass_msun=21.2,
        spin=0.95,
        distance_kpc=2.22,
        inclination=64.0,
        camera_distance=24.0,
        disk_outer=18.0,
        disk_temperature=8200.0,
        sky="deep",
        spin_note="a = 0.95 (spin measurement; Miller-Jones et al. 2021).",
    ),
    "stellar": AstrophysicalPreset(
        key="stellar",
        label="Stellar-mass",
        subtitle="10 solar masses, moderate spin",
        description=(
            "A textbook stellar-mass black hole.  The horizon is only 59 km across; the "
            "disk completes an orbit at the ISCO in about 4 minutes."
        ),
        mass_msun=10.0,
        spin=0.60,
        distance_kpc=3.0,
        inclination=78.0,
        camera_distance=26.0,
        disk_outer=20.0,
        disk_temperature=8800.0,
        sky="galactic",
    ),
    "schwarzschild": AstrophysicalPreset(
        key="schwarzschild",
        label="Schwarzschild",
        subtitle="A non-rotating reference",
        description=(
            "The exact Schwarzschild solution: a spherical horizon at 2 M, a photon sphere "
            "at 3 M, the ISCO at 6 M and a perfectly circular shadow of radius 3√3 M.  "
            "The reference against which every rotating image is measured."
        ),
        mass_msun=4.297e6,
        spin=0.0,
        distance_kpc=8.277,
        inclination=84.0,
        camera_distance=27.0,
        disk_outer=21.0,
        disk_temperature=7400.0,
        sky="deep",
    ),
    "extremal": AstrophysicalPreset(
        key="extremal",
        label="Extremal",
        subtitle="a = 0.998, prograde disk",
        description=(
            "The practical spin limit.  The prograde ISCO is 1.24 M, the horizon 1.06 M, "
            "and the shadow is displaced and flattened on the approaching side.  "
            "The disk's inner edge is deep in the strong field."
        ),
        mass_msun=1.0e8,
        spin=0.998,
        distance_kpc=None,
        inclination=80.0,
        camera_distance=20.0,
        disk_outer=17.0,
        disk_temperature=7000.0,
        sky="cinematic",
        spin_note="Near the Thorne limit for a thin disk (0.998).",
    ),
}


@dataclass(frozen=True)
class CameraPreset:
    key: str
    label: str
    distance: float
    inclination: float
    azimuth: float
    fov: float
    description: str


CAMERA_PRESETS: dict[str, CameraPreset] = {
    "establishing": CameraPreset(
        "establishing", "Establishing", 30.0, 78.0, 24.0, 40.0,
        "Three-quarter view; disk, shadow and lensed sky.",
    ),
    "edge_on": CameraPreset(
        "edge_on", "Edge-on", 26.0, 87.5, 10.0, 46.0,
        "The classic view: the far side of the disk arcs over the shadow.",
    ),
    "inclined": CameraPreset(
        "inclined", "Inclined", 26.0, 62.0, 36.0, 44.0,
        "Shows the disk's face and the Doppler-brightened approaching side.",
    ),
    "polar": CameraPreset(
        "polar", "Polar", 24.0, 32.0, 0.0, 46.0,
        "Looking down the spin axis at the nearly circular shadow.",
    ),
    "close": CameraPreset(
        "close", "Close pass", 13.0, 84.0, 0.0, 62.0,
        "Inside the strong-field region; extreme lensing and aberration.",
    ),
    "wide": CameraPreset(
        "wide", "Wide field", 60.0, 80.0, 60.0, 30.0,
        "A distant, compressed view with the full disk in frame.",
    ),
}

SKY_PRESETS = ("deep", "galactic", "cinematic")


def preset_list() -> list[AstrophysicalPreset]:
    return list(PRESETS.values())


def get_preset(name: str) -> AstrophysicalPreset:
    try:
        return PRESETS[name]
    except KeyError:
        raise ValueError(f"unknown preset {name!r}") from None


def apply_preset(config: SimulationConfig, name: str) -> SimulationConfig:
    """Return a copy of ``config`` with the astrophysical preset applied.

    Quality, post-processing, exposure and UI state are preserved; the preset
    changes the physical object, disk geometry and camera framing.
    """
    p = get_preset(name)
    out = config.copy()
    out.active_preset = name
    out.black_hole.model = "schwarzschild" if p.spin == 0.0 else "kerr"
    out.black_hole.mass_msun = p.mass_msun
    out.black_hole.spin = max(0.0, min(0.999, p.spin))
    out.disk.enabled = True
    out.disk.inner_radius = 0.0
    out.disk.outer_radius = p.disk_outer
    out.disk.temperature = p.disk_temperature
    out.camera.distance = p.camera_distance
    out.camera.inclination = p.inclination
    out.camera.azimuth = 24.0 if name != "m87" else 0.0
    if p.sky == "cinematic":
        out.sky.nebula = 0.75
        out.sky.milky_way = 0.9
        out.sky.star_brightness = 1.15
    elif p.sky == "galactic":
        out.sky.nebula = 0.45
        out.sky.milky_way = 1.0
        out.sky.star_brightness = 1.0
    else:
        out.sky.nebula = 0.6
        out.sky.milky_way = 0.45
        out.sky.star_brightness = 0.95
    return out


def apply_camera_preset(config: SimulationConfig, name: str) -> SimulationConfig:
    try:
        p = CAMERA_PRESETS[name]
    except KeyError:
        raise ValueError(f"unknown camera preset {name!r}") from None
    out = config.copy()
    out.camera.distance = p.distance
    out.camera.inclination = p.inclination
    out.camera.azimuth = p.azimuth
    out.camera.fov = p.fov
    return out


def preset_summary(name: str) -> str:
    p = get_preset(name)
    if p.distance_kpc is None:
        return f"{p.mass_msun:.3g} M☉"
    return f"{p.mass_msun:.3g} M☉ · {p.distance_kpc:,.0f} kpc"


def angular_shadow_diameter_microarcsec(mass_msun: float, distance_kpc: float, spin: float = 0.0) -> float:
    """Angular diameter of the shadow, in µas, for a given mass and distance."""
    from .physics import constants as c
    from .physics import units

    if distance_kpc <= 0 or mass_msun <= 0:
        raise ValueError("mass and distance must be positive")
    b = 3.0 * math.sqrt(3.0) * units.geometric_mass_m(mass_msun)
    if spin > 0:
        from .physics import kerr

        b = kerr.bardeen_shadow_curve(spin, math.pi / 2).b_max * units.geometric_mass_m(mass_msun)
    return 2.0 * b / (distance_kpc * c.KPC) / c.MICROARCSEC
