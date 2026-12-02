"""Analytic quantities for the Schwarzschild spacetime.

All radii are in units of the gravitational radius ``M = GM/c²`` unless stated.
Set ``mass`` to any positive value to scale; the geometry is scale-free.
"""

from __future__ import annotations

import math


def horizon_radius(mass: float = 1.0) -> float:
    """Event horizon: ``r_s = 2M``."""
    _check_mass(mass)
    return 2.0 * mass


def photon_sphere_radius(mass: float = 1.0) -> float:
    """Unstable circular photon orbit: ``r_ph = 3M``."""
    _check_mass(mass)
    return 3.0 * mass


def isco_radius(mass: float = 1.0) -> float:
    """Innermost stable circular orbit: ``r_ISCO = 6M``."""
    _check_mass(mass)
    return 6.0 * mass


def critical_impact_parameter(mass: float = 1.0) -> float:
    """Critical impact parameter of the shadow: ``b_c = 3√3 M``."""
    _check_mass(mass)
    return 3.0 * math.sqrt(3.0) * mass


def shadow_angular_radius(observer_radius: float, mass: float = 1.0) -> float:
    """Angular radius of the shadow seen by a static observer.

    ``sin α = b_c √(1 − r_s/r_obs) / r_obs``.  Returns radians.
    The observer must be outside the photon sphere.
    """
    _check_mass(mass)
    r = float(observer_radius)
    if r <= 3.0 * mass:
        raise ValueError("observer must be outside the photon sphere")
    b = critical_impact_parameter(mass)
    s = b * math.sqrt(max(0.0, 1.0 - 2.0 * mass / r)) / r
    return math.asin(min(1.0, s))


def impact_parameter_from_angle(angle_rad: float, observer_radius: float, mass: float = 1.0) -> float:
    """Impact parameter of a ray measured at angle ``α`` by a static observer."""
    _check_mass(mass)
    if not 0.0 <= angle_rad <= math.pi / 2:
        raise ValueError("angle must be in [0, π/2]")
    return observer_radius * math.sin(angle_rad) / math.sqrt(max(1e-12, 1.0 - 2.0 * mass / observer_radius))


def circular_orbit_omega(r: float, mass: float = 1.0) -> float:
    """Coordinate angular velocity of a circular geodesic, ``√(M/r³)``."""
    _check_mass(mass)
    if r <= 3.0 * mass:
        raise ValueError("circular photon orbit or inside it")
    return math.sqrt(mass / (r**3))


def circular_orbit_period(r: float, mass: float = 1.0) -> float:
    """Coordinate period ``2π/Ω`` in geometric units."""
    return 2.0 * math.pi / circular_orbit_omega(r, mass)


def circular_orbit_time_dilation(r: float, mass: float = 1.0) -> float:
    """``dt/dτ`` for a circular geodesic: ``1/√(1 − 3M/r)``."""
    _check_mass(mass)
    if r <= 3.0 * mass:
        raise ValueError("no stable circular geodesic at or inside 3M")
    return 1.0 / math.sqrt(1.0 - 3.0 * mass / r)


def circular_orbit_energy(r: float, mass: float = 1.0) -> float:
    """Specific energy ``E = −u_t`` of a circular geodesic."""
    _check_mass(mass)
    if r <= 3.0 * mass:
        raise ValueError("no circular geodesic at or inside 3M")
    # E = (1 − 2M/r) / √(1 − 3M/r) for Schwarzschild circular orbits
    return (1.0 - 2.0 * mass / r) / math.sqrt(1.0 - 3.0 * mass / r)


def circular_orbit_angular_momentum(r: float, mass: float = 1.0) -> float:
    """Specific angular momentum ``L_z = u_φ`` of a circular geodesic."""
    _check_mass(mass)
    if r <= 3.0 * mass:
        raise ValueError("no circular geodesic at or inside 3M")
    return math.sqrt(mass * r) / math.sqrt(1.0 - 3.0 * mass / r)


def gravitational_redshift_static(r: float, mass: float = 1.0) -> float:
    """Redshift ``z = 1/√(1 − r_s/r) − 1`` for a static emitter."""
    _check_mass(mass)
    if r <= 2.0 * mass:
        raise ValueError("emitter is at or inside the horizon")
    return 1.0 / math.sqrt(1.0 - 2.0 * mass / r) - 1.0


def weak_field_deflection(impact_parameter: float, mass: float = 1.0) -> float:
    """Leading-order deflection ``4M/b`` (radians).  Valid for ``b ≫ M``."""
    if impact_parameter <= 0:
        raise ValueError("impact parameter must be positive")
    return 4.0 * mass / impact_parameter


def _check_mass(mass: float) -> None:
    if not math.isfinite(mass) or mass <= 0:
        raise ValueError(f"mass must be a positive finite number, got {mass!r}")
