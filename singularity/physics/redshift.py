"""Frequency shifts for emission from a relativistic accretion disk."""

from __future__ import annotations

import math

from . import kerr as _kerr
from . import schwarzschild as _sch


def g_factor(
    r: float,
    spin: float,
    xi: float,
    mass: float = 1.0,
    prograde: bool = True,
) -> float:
    """Observed/emitted frequency ratio for a circular equatorial orbit.

    ``xi = L_z/E`` is the photon's conserved angular momentum per unit energy.
    Includes gravitational redshift, transverse Doppler and orbital Doppler.
    """
    return _kerr.g_factor(r, spin, xi, mass, prograde)


def observed_temperature(emitted_temperature: float, g: float) -> float:
    """Blackbody colour temperature seen by the observer: ``T_obs = g T_emit``."""
    if emitted_temperature < 0:
        raise ValueError("temperature must be non-negative")
    return emitted_temperature * g


def bolometric_intensity_boost(g: float) -> float:
    """Liouville theorem: ``I_obs = g⁴ I_emit`` for bolometric intensity."""
    return g**4


def redshift_from_g(g: float) -> float:
    """Spectroscopic redshift ``z = ν_emit/ν_obs − 1 = 1/g − 1``."""
    if g == 0:
        return float("inf")
    return 1.0 / g - 1.0


def gravitational_redshift_static(r: float, mass: float = 1.0) -> float:
    """Redshift of a static emitter in Schwarzschild: ``z = 1/√(1−r_s/r) − 1``."""
    return _sch.gravitational_redshift_static(r, mass)


def doppler_factor(beta: float, angle: float) -> float:
    """Special-relativistic Doppler factor for speed ``beta`` and viewing angle.

    ``angle`` is measured in the emitter frame between the velocity and the
    line of sight to the observer.  Included for the science panel's
    explanation; the renderer uses the exact Kerr ``g`` factor.
    """
    if not 0.0 <= abs(beta) < 1.0:
        raise ValueError("|beta| must be < 1")
    gamma = 1.0 / math.sqrt(1.0 - beta * beta)
    return 1.0 / (gamma * (1.0 - beta * math.cos(angle)))


def combined_redshift(
    r: float,
    spin: float,
    xi: float,
    mass: float = 1.0,
    prograde: bool = True,
) -> tuple[float, float]:
    """Return ``(g, z)`` for a photon with given impact parameter."""
    g = g_factor(r, spin, xi, mass, prograde)
    return g, redshift_from_g(g)
