"""Conversions between geometric units and SI, plus human-readable formatting."""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import constants as c


def geometric_mass_m(mass_msun: float) -> float:
    """Gravitational radius ``GM/c²`` for a mass in solar masses, in metres."""
    if mass_msun <= 0:
        raise ValueError("mass must be positive")
    return c.G * mass_msun * c.M_SUN / (c.C * c.C)


def geometric_time_s(mass_msun: float) -> float:
    """Time unit ``GM/c³`` for a mass in solar masses, in seconds."""
    if mass_msun <= 0:
        raise ValueError("mass must be positive")
    return c.G * mass_msun * c.M_SUN / (c.C**3)


def schwarzschild_radius_m(mass_msun: float) -> float:
    return 2.0 * geometric_mass_m(mass_msun)


def length_m(length_geom: float, mass_msun: float) -> float:
    """Convert a length in gravitational radii to metres."""
    return length_geom * geometric_mass_m(mass_msun)


def time_s(time_geom: float, mass_msun: float) -> float:
    """Convert a time in geometric units to seconds."""
    return time_geom * geometric_time_s(mass_msun)


def frequency_hz(omega_geom: float, mass_msun: float) -> float:
    """Convert an angular frequency in ``1/M`` to Hz."""
    return omega_geom / (2.0 * math.pi * geometric_time_s(mass_msun))


def angular_size_rad(impact_parameter_geom: float, distance_m: float) -> float:
    """Small-angle angular size of an impact parameter at a distance."""
    if distance_m <= 0:
        raise ValueError("distance must be positive")
    return impact_parameter_geom * geometric_mass_m(1.0) / distance_m


def format_mass(mass_msun: float) -> str:
    if mass_msun < 1e3:
        return f"{mass_msun:.3g} M☉"
    if mass_msun < 1e6:
        return f"{mass_msun / 1e3:.2f}×10³ M☉"
    if mass_msun < 1e9:
        return f"{mass_msun / 1e6:.2f}×10⁶ M☉"
    return f"{mass_msun / 1e9:.2f}×10⁹ M☉"


def format_length(metres: float) -> str:
    """Format a length with a sensible unit."""
    a = abs(metres)
    if a >= 0.05 * c.PARSEC:
        return f"{metres / c.PARSEC:.3g} pc"
    if a >= 0.05 * c.AU:
        return f"{metres / c.AU:.3g} AU"
    if a >= 1e3:
        return f"{metres / c.KM:,.1f} km"
    if a >= 1.0:
        return f"{metres:.3g} m"
    return f"{metres * 100:.2f} cm"


def format_distance(metres: float) -> str:
    if metres >= 0.1 * c.MPC:
        return f"{metres / c.MPC:.2f} Mpc"
    if metres >= 0.1 * c.KPC:
        return f"{metres / c.KPC:.2f} kpc"
    if metres >= 0.1 * c.PARSEC:
        return f"{metres / c.PARSEC:.2f} pc"
    if metres >= 0.02 * c.AU:
        return f"{metres / c.AU:.3g} AU"
    return format_length(metres)


def format_time(seconds: float) -> str:
    a = abs(seconds)
    if a < 1e-3:
        return f"{seconds * 1e6:.3g} µs"
    if a < 1.0:
        return f"{seconds * 1e3:.3g} ms"
    if a < 120.0:
        return f"{seconds:.3g} s"
    if a < 7200.0:
        return f"{seconds / 60.0:.3g} min"
    if a < 2.0 * c.DAY:
        return f"{seconds / 3600.0:.3g} h"
    if a < 2.0 * c.YEAR:
        return f"{seconds / c.DAY:.3g} d"
    return f"{seconds / c.YEAR:.3g} yr"


def format_angle(radians: float, distance_m: float | None = None, mass_msun: float = 1.0) -> str:
    if distance_m is not None:
        radians = angular_size_rad(radians, distance_m)
    micro = radians / c.MICROARCSEC
    if abs(micro) < 1000:
        return f"{micro:.2f} µas"
    if abs(micro) < 1e6:
        return f"{micro / 1000.0:.2f} mas"
    return f"{math.degrees(radians):.3g}°"


@dataclass(frozen=True)
class PhysicalScale:
    """Derived physical scales for a given black-hole mass."""

    mass_msun: float

    @property
    def length_m(self) -> float:
        return geometric_mass_m(self.mass_msun)

    @property
    def time_s(self) -> float:
        return geometric_time_s(self.mass_msun)

    @property
    def schwarzschild_radius_m(self) -> float:
        return 2.0 * self.length_m

    def length_km(self, r_geom: float) -> float:
        return r_geom * self.length_m / c.KM

    def time(self, t_geom: float) -> float:
        return t_geom * self.time_s
