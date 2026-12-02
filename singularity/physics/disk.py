"""Relativistic thin accretion-disk model.

The model is the standard Shakura–Sunyaev / Novikov–Thorne-inspired temperature
profile, with the inner radius at the ISCO and a local-blackbody spectrum.
Turbulence in the renderer is procedural and is *not* a magnetohydrodynamic
simulation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import constants as _c
from . import kerr as _kerr
from . import units as _units

# The Newtonian thin-disk temperature profile
#   T ∝ x^{-3/4} (1 - x^{-1/2})^{1/4},  x = r/r_in
# peaks at x = 49/36.
PEAK_RADIUS_FACTOR = 49.0 / 36.0


def _profile(x: np.ndarray | float) -> np.ndarray | float:
    x = np.asarray(x, dtype=float)
    inner = np.maximum(1.0 - 1.0 / np.maximum(x, 1.0), 0.0)
    return x ** (-0.75) * inner**0.25


_PROFILE_PEAK = float(_profile(PEAK_RADIUS_FACTOR))


def normalized_temperature(r: np.ndarray | float, r_in: float, t_peak: float) -> np.ndarray | float:
    """Thin-disk temperature normalized so that its maximum is ``t_peak``.

    Below ``r_in`` the temperature is zero.  ``r`` and ``r_in`` must use the
    same units (geometric radii are convenient).
    """
    if r_in <= 0 or t_peak < 0:
        raise ValueError("r_in must be positive and t_peak non-negative")
    x = np.asarray(r, dtype=float) / r_in
    val = np.where(x > 1.0, _profile(x) / _PROFILE_PEAK, 0.0)
    out = t_peak * val
    return float(out) if np.ndim(out) == 0 else out


def peak_temperature_radius(r_in: float) -> float:
    return PEAK_RADIUS_FACTOR * r_in


@dataclass(frozen=True)
class DiskRadii:
    inner: float
    outer: float
    isco: float
    prograde: bool

    @property
    def ratio(self) -> float:
        return self.outer / self.inner


def default_radii(
    spin: float = 0.0,
    mass: float = 1.0,
    prograde: bool = True,
    outer: float | None = None,
) -> DiskRadii:
    """Default disk geometry: ISCO inner edge, outer edge from the presets."""
    isco = _kerr.isco_radius(spin, mass, prograde)
    if outer is None:
        outer = 18.0 * mass
    if outer <= isco:
        outer = isco * 2.2
    return DiskRadii(inner=isco, outer=outer, isco=isco, prograde=prograde)


def orbital_period(r: float, spin: float, mass: float = 1.0, prograde: bool = True) -> float:
    """Coordinate orbital period in geometric units."""
    omega = _kerr.circular_orbit_omega(r, spin, mass, prograde)
    return 2.0 * math.pi / abs(omega)


def orbital_period_seconds(r: float, spin: float, mass_msun: float, prograde: bool = True) -> float:
    """Physical orbital period at radius ``r`` (in gravitational radii)."""
    mass = 1.0
    period = orbital_period(r, spin, mass, prograde)
    return period * _units.geometric_time_s(mass_msun)


def radiative_efficiency(spin: float, prograde: bool = True) -> float:
    """Thin-disk efficiency ``1 − E_ISCO`` (0.057 for Schwarzschild)."""
    return _kerr.orbital_efficiency(spin, 1.0, prograde)


def isco_omega(spin: float, prograde: bool = True) -> float:
    return _kerr.circular_orbit_omega(_kerr.isco_radius(spin, 1.0, prograde), spin, 1.0, prograde)


# --- Colour -----------------------------------------------------------------

def blackbody_srgb(temperature_k: float) -> tuple[float, float, float]:
    """Approximate sRGB colour of a blackbody at ``T`` kelvin.

    Uses the Tanner Helland piecewise fit (1000–40000 K).  It is a display
    approximation, not a colorimetric conversion; the renderer uses a GLSL
    variant of the same fit.  Values are in [0, 1].
    """
    t = max(1000.0, min(40000.0, float(temperature_k))) / 100.0
    if t <= 66.0:
        r = 255.0
        g = 99.4708025861 * math.log(t) - 161.1195681661 if t > 0 else 0.0
        b = 0.0 if t <= 19.0 else 138.5177312231 * math.log(t - 10.0) - 305.0447927307
    else:
        r = 329.698727446 * (t - 60.0) ** -0.1332047592
        g = 288.1221695283 * (t - 60.0) ** -0.0755148492
        b = 255.0
    return tuple(max(0.0, min(1.0, v / 255.0)) for v in (r, g, b))  # type: ignore[return-value]


def _srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def blackbody_linear_rgb(temperature_k: float) -> tuple[float, float, float]:
    """Blackbody colour in linear sRGB (display-referred approximation)."""
    r, g, b = blackbody_srgb(temperature_k)
    return _srgb_to_linear(r), _srgb_to_linear(g), _srgb_to_linear(b)


def disk_contrast(temperature_k: float, reference_k: float = 6500.0) -> float:
    """Relative bolometric brightness ``(T/T_ref)⁴``."""
    return (max(temperature_k, 0.0) / reference_k) ** 4


def temperature_at_inner_edge(spin: float, t_peak: float, prograde: bool = True) -> float:
    """Temperature at the ISCO for the normalized profile."""
    isco = _kerr.isco_radius(spin, 1.0, prograde)
    return float(normalized_temperature(isco, isco, t_peak))


def default_temperature_for_mass(mass_msun: float, eddington_ratio: float = 0.1) -> float:
    """A rough thin-disk peak temperature scaling.

    Uses the standard ``T ∝ M^{-1/4}`` scaling anchored at a 10 M☉ black hole
    with a 10⁷ K peak.  This is a heuristic for presets and is documented as
    such; the user can override the temperature.
    """
    if mass_msun <= 0:
        raise ValueError("mass must be positive")
    return 1.0e7 * (10.0 / mass_msun) ** 0.25 * (eddington_ratio / 0.1) ** 0.25


def format_temperature(t: float) -> str:
    if t >= 1e6:
        return f"{t / 1e6:.2f}×10⁶ K"
    if t >= 1e3:
        return f"{t / 1e3:.1f}×10³ K"
    return f"{t:.0f} K"
