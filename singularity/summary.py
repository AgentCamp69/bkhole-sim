"""Human-readable derived quantities for the interface and the CLI.

The renderer is scale-free in units of M; this module converts the interesting
radii and times into SI/astrophysical units for the live dashboard.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .config import SimulationConfig
from .physics import constants as c
from .physics import disk, kerr, units
from .presets import PRESETS, get_preset


@dataclass
class Summary:
    values: dict[str, str]
    raw: dict[str, float]


def _fmt(value: float, digits: int = 2) -> str:
    if not math.isfinite(value):
        return "—"
    return f"{value:.{digits}f}"


def build_summary(config: SimulationConfig, fps: float = 0.0) -> Summary:
    a = config.spin
    mass = config.black_hole.mass_msun
    prograde = config.disk.prograde
    scale = units.PhysicalScale(mass)

    r_plus = kerr.horizon_radius(a, 1.0)
    r_minus = kerr.inner_horizon_radius(a, 1.0)
    isco = config.disk_inner
    inner = max(isco, kerr.horizon_radius(a, 1.0) * 1.001)
    outer = max(config.disk.outer_radius, inner * 1.05)
    photon = kerr.photon_orbit_radii(a, 1.0)
    efficiency = kerr.orbital_efficiency(a, 1.0, prograde)
    period = disk.orbital_period_seconds(isco, a, mass, prograde)
    t_peak = config.disk.temperature
    t_inner = disk.temperature_at_inner_edge(a, t_peak, prograde)

    try:
        preset = get_preset(config.active_preset)
        distance_kpc = preset.distance_kpc
    except ValueError:
        distance_kpc = None
    if distance_kpc is None:
        # Cinematic presets have no distance; use a nominal 8.3 kpc for the
        # angular-size row so the number is still meaningful.
        distance_kpc = 8.277
        distance_note = "assumed"
    else:
        distance_note = f"{distance_kpc:,.0f} kpc"
    shadow_uas = 0.0
    if mass > 0 and distance_kpc > 0:
        from .presets import angular_shadow_diameter_microarcsec

        shadow_uas = angular_shadow_diameter_microarcsec(mass, distance_kpc, a)

    shadow_m = kerr.bardeen_shadow_curve(a, math.pi / 2, 1.0).b_max * units.geometric_mass_m(mass)
    shadow_km = shadow_m / c.KM
    rs_km = scale.schwarzschild_radius_m / c.KM
    horizon_km = r_plus * scale.length_m / c.KM
    inner_km = inner * scale.length_m / c.KM
    outer_km = outer * scale.length_m / c.KM

    values = {
        "mass": units.format_mass(mass),
        "distance": distance_note,
        "rs": f"{rs_km:,.2f} km",
        "horizon": f"{r_plus:.3f} M · {horizon_km:,.1f} km",
        "inner_horizon": f"{r_minus:.3f} M",
        "isco": f"{isco:.3f} M · {inner_km:,.1f} km",
        "disk": f"{inner:.2f} – {outer:.2f} M",
        "photon": f"{photon[0]:.3f} / {photon[1]:.3f} M",
        "shadow": f"{shadow_uas:,.1f} µas" if shadow_uas > 0 else "—",
        "shadow_km": f"{shadow_km:,.1f} km",
        "temperature": f"{t_peak:,.0f} K (peak)",
        "t_inner": f"{t_inner:,.0f} K (inner edge)",
        "period": units.format_time(period),
        "efficiency": f"{efficiency * 100:.1f} %",
        "camera": f"{config.camera.inclination:.1f}° · {config.camera.distance:.1f} M",
        "fov": f"{config.camera.fov:.1f}°",
        "quality": config.render.quality.upper(),
        "fps": f"{fps:.0f} fps" if fps > 0 else "—",
    }
    raw = {
        "mass": mass,
        "spin": a,
        "horizon": r_plus,
        "isco": isco,
        "shadow_uas": shadow_uas,
        "period_s": period,
        "efficiency": efficiency,
    }
    return Summary(values, raw)
