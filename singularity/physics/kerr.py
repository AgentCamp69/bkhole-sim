"""Analytic quantities for the Kerr spacetime.

Conventions
-----------
* Geometric units, ``G = c = 1``.
* ``a`` is the dimensionless spin in ``[0, 1]``, positive along ``+z``.
* ``mass`` is the gravitational radius ``M``; results scale linearly with it.
* ``prograde=True`` means the disk orbits in the same sense as the spin.

The horizon, ISCO, photon-orbit and redshift formulas are standard results for
the Kerr metric in Boyer–Lindquist coordinates.  Where a closed form is awkward
(e.g. the shadow curve) the implementation uses the exact parametric
Bardeen construction and numerical root finding, not a fit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def _check_spin(a: float) -> float:
    a = float(a)
    if not math.isfinite(a) or a < 0.0 or a > 1.0:
        raise ValueError(f"spin must satisfy 0 ≤ a ≤ 1, got {a!r}")
    return a


def _check_mass(mass: float) -> float:
    mass = float(mass)
    if not math.isfinite(mass) or mass <= 0.0:
        raise ValueError(f"mass must be positive and finite, got {mass!r}")
    return mass


def horizon_radius(a: float, mass: float = 1.0) -> float:
    """Outer event horizon ``r_+ = M + √(M² − a²)``."""
    a = _check_spin(a)
    mass = _check_mass(mass)
    return mass + math.sqrt(max(0.0, mass * mass - a * a * mass * mass))


def inner_horizon_radius(a: float, mass: float = 1.0) -> float:
    """Cauchy horizon ``r_- = M − √(M² − a²)`` (a coordinate surface)."""
    a = _check_spin(a)
    mass = _check_mass(mass)
    return mass - math.sqrt(max(0.0, mass * mass - a * a * mass * mass))


def ergosphere_equatorial(a: float, mass: float = 1.0) -> float:
    """Equatorial ergosphere boundary ``r = 2M`` (independent of spin)."""
    _check_spin(a)
    return 2.0 * _check_mass(mass)


def ergosphere_radius(theta: float, a: float, mass: float = 1.0) -> float:
    """Ergosphere radius at polar angle ``theta``: ``M + √(M² − a²cos²θ)``."""
    a = _check_spin(a)
    mass = _check_mass(mass)
    c = math.cos(theta)
    return mass + math.sqrt(max(0.0, mass * mass - a * a * mass * mass * c * c))


def angular_velocity_horizon(a: float, mass: float = 1.0) -> float:
    """Angular velocity of the horizon, ``Ω_H = a/(2 M r_+)``."""
    a = _check_spin(a)
    mass = _check_mass(mass)
    return a * mass / (2.0 * mass * mass * horizon_radius(a, mass))


def zamo_angular_velocity(r: float, a: float, mass: float = 1.0) -> float:
    """Zero-angular-momentum-observer angular velocity in the equatorial plane."""
    a = _check_spin(a)
    mass = _check_mass(mass)
    if r < horizon_radius(a, mass) * (1.0 - 1e-10):
        raise ValueError("r must be outside the horizon")
    # ω = −g_tφ/g_φφ at θ = π/2
    return 2.0 * a * mass * mass / (r**3 + a * a * mass * mass * r + 2.0 * a * a * mass**3)


def _photon_function(r: float, a: float, mass: float, prograde: bool) -> float:
    # r² − 3Mr ± 2a√(Mr) = 0 ; + for prograde
    sign = 1.0 if prograde else -1.0
    return r * r - 3.0 * mass * r + sign * 2.0 * a * mass * math.sqrt(mass * r)


def photon_orbit_radii(a: float, mass: float = 1.0) -> tuple[float, float]:
    """Radii of the prograde and retrograde spherical photon orbits.

    Returns ``(r_prograde, r_retrograde)``.  For ``a = 0`` both are ``3M``.
    These are *photon* orbits, not the ISCO.
    """
    a = _check_spin(a)
    mass = _check_mass(mass)
    if a < 1e-10:
        return 3.0 * mass, 3.0 * mass
    if a > 1.0 - 1e-9:
        return mass, 4.0 * mass

    def solve(prograde: bool) -> float:
        lo = horizon_radius(a, mass) * (1.0 + 1e-10)
        hi = 8.0 * mass
        f_lo = _photon_function(lo, a, mass, prograde)
        f_hi = _photon_function(hi, a, mass, prograde)
        if f_lo * f_hi > 0:
            # extremal cases can have the root on the horizon; scan finely
            xs = np.linspace(lo, hi, 4000)
            vals = [_photon_function(x, a, mass, prograde) for x in xs]
            for x0, v0, x1, v1 in zip(xs, xs[1:], vals, vals[1:]):
                if v0 == 0.0:
                    return float(x0)
                if v0 * v1 < 0.0:
                    lo, hi = float(x0), float(x1)
                    f_lo = v0
                    break
            else:
                raise RuntimeError("photon orbit root not bracketed")
        for _ in range(90):
            mid = 0.5 * (lo + hi)
            f_mid = _photon_function(mid, a, mass, prograde)
            if f_lo * f_mid <= 0.0:
                hi = mid
            else:
                lo = mid
                f_lo = f_mid
        return 0.5 * (lo + hi)

    return solve(True), solve(False)


def isco_radius(a: float, mass: float = 1.0, prograde: bool = True) -> float:
    """Innermost stable circular orbit (Bardeen, Press & Teukolsky 1972).

    ``a = 0`` gives ``6M``; ``a = 1`` gives ``M`` (prograde) or ``9M``
    (retrograde).
    """
    a = _check_spin(a)
    mass = _check_mass(mass)
    # The classic dimensionless formula uses a in [0,1] and the ± branch.
    z1 = 1.0 + (1.0 - a * a) ** (1.0 / 3.0) * ((1.0 + a) ** (1.0 / 3.0) + (1.0 - a) ** (1.0 / 3.0))
    z2 = math.sqrt(3.0 * a * a + z1 * z1)
    sign = -1.0 if prograde else 1.0
    r = 3.0 + z2 + sign * math.sqrt(max(0.0, (3.0 - z1) * (3.0 + z1 + 2.0 * z2)))
    return r * mass


def _photon_impact_parameters(r: float, a: float, mass: float = 1.0) -> tuple[float, float]:
    """Conserved ``(ξ, η)`` of a spherical photon orbit at radius ``r``."""
    a = _check_spin(a)
    mass = _check_mass(mass)
    if a < 1e-12:
        raise ValueError("ξ, η parameterisation is singular at a = 0")
    delta = r * r - 2.0 * mass * r + a * a * mass * mass
    if abs(delta) < 1e-14:
        raise ValueError("photon orbit lies on the horizon")
    xi = -(r**3 - 3.0 * mass * r**2 + a * a * mass * r + a * a * mass**3) / (
        a * mass * (r - mass)
    )
    eta = (r * r + a * a * mass * mass - a * mass * xi) ** 2 / delta - (xi - a * mass) ** 2
    return float(xi), float(eta)


def bardeen_shadow_curve(
    a: float,
    inclination: float,
    mass: float = 1.0,
    samples: int = 512,
) -> "ShadowCurve":
    """Analytic critical curve of the Kerr shadow (Bardeen 1973).

    ``inclination`` is measured from the spin axis (0 = face-on, π/2 =
    edge-on).  Returns celestial coordinates ``(alpha, beta)`` in units of the
    gravitational radius.  This is the shadow seen by a distant observer; it is
    used for the science panel and for validation, not for the ray-traced image.
    """
    a = _check_spin(a)
    mass = _check_mass(mass)
    inc = float(inclination)
    if not 0.0 <= inc <= math.pi:
        raise ValueError("inclination must be in [0, π]")

    if a < 1e-9:
        b = 3.0 * math.sqrt(3.0) * mass
        t = np.linspace(0.0, 2.0 * math.pi, samples, endpoint=False)
        return ShadowCurve(
            alpha=b * np.cos(t),
            beta=b * np.sin(t),
            radii=np.full_like(t, 3.0 * mass),
            xi=np.zeros_like(t),
            eta=np.full_like(t, b * b),
            spin=a,
            mass=mass,
            inclination=inc,
        )

    r1, r2 = photon_orbit_radii(a, mass)
    radii = np.linspace(r1, r2, samples)
    if inc < 1e-3:
        inc = 1e-3  # avoid the coordinate singularity at the pole
    sin_i = math.sin(inc)
    cos_i = math.cos(inc)
    cot_i = cos_i / sin_i

    xi = -(radii**3 - 3.0 * mass * radii**2 + a * a * mass * radii + a * a * mass**3) / (
        a * mass * (radii - mass)
    )
    delta = radii * radii - 2.0 * mass * radii + a * a * mass * mass
    eta = (radii**2 + a * a * mass**2 - a * mass * xi) ** 2 / delta - (xi - a * mass) ** 2
    alpha = -xi / sin_i
    beta_sq = eta + a * a * mass**2 * cos_i * cos_i - xi * xi * cot_i * cot_i
    beta = np.sqrt(np.maximum(beta_sq, 0.0))

    return ShadowCurve(
        alpha=alpha,
        beta=beta,
        radii=radii,
        xi=xi,
        eta=eta,
        spin=a,
        mass=mass,
        inclination=inc,
    )


@dataclass(frozen=True)
class ShadowCurve:
    """Critical curve in celestial coordinates (units of ``M``)."""

    alpha: np.ndarray
    beta: np.ndarray
    radii: np.ndarray
    xi: np.ndarray
    eta: np.ndarray
    spin: float
    mass: float
    inclination: float

    @property
    def b_max(self) -> float:
        """Largest impact parameter on the critical curve."""
        return float(np.max(np.hypot(self.alpha, self.beta)))

    @property
    def b_min(self) -> float:
        return float(np.min(np.hypot(self.alpha, self.beta)))

    @property
    def alpha_range(self) -> tuple[float, float]:
        return float(np.min(self.alpha)), float(np.max(self.alpha))

    def angular_diameter(self, observer_radius: float) -> float:
        """Distant-observer angular diameter, ``2 atan(b_max/r_obs)``.

        This is an approximation for a static observer at finite radius; the
        exact apparent size requires ray tracing (which the renderer does).
        """
        if observer_radius <= self.mass * 1.5:
            raise ValueError("observer too close")
        return 2.0 * math.atan(self.b_max / observer_radius)

    def as_points(self) -> np.ndarray:
        """Closed polygon of both branches (for plotting)."""
        top = np.column_stack([self.alpha, self.beta])
        bot = np.column_stack([self.alpha, -self.beta])[::-1]
        return np.vstack([top, bot])


def circular_orbit_omega(r: float, a: float, mass: float = 1.0, prograde: bool = True) -> float:
    """Coordinate angular velocity of a circular equatorial geodesic.

    ``Ω = ±√M / (r^{3/2} ± a√M)``, upper signs for prograde.
    """
    a = _check_spin(a)
    mass = _check_mass(mass)
    if r <= horizon_radius(a, mass):
        raise ValueError("r must be outside the horizon")
    sign = 1.0 if prograde else -1.0
    denom = r**1.5 + sign * a * mass * math.sqrt(mass)
    if abs(denom) < 1e-12:
        raise ValueError("circular orbit has divergent angular velocity at this radius")
    return sign * math.sqrt(mass) / denom


def _equatorial_metric(r: float, a: float, mass: float) -> tuple[float, float, float]:
    """BL metric components ``(g_tt, g_tφ, g_φφ)`` at θ = π/2."""
    g_tt = -(1.0 - 2.0 * mass / r)
    g_tphi = -2.0 * a * mass * mass / r  # = −2 M a_phys / r at Σ = r²
    g_phiphi = r * r + a * a * mass * mass + 2.0 * mass * a * a * mass * mass / r
    return g_tt, g_tphi, g_phiphi


def circular_orbit_energy_momentum(
    r: float, a: float, mass: float = 1.0, prograde: bool = True
) -> tuple[float, float]:
    """Specific energy and angular momentum of a circular equatorial orbit.

    Computed directly from the 4-velocity normalisation, so the same code works
    for Schwarzschild (``a = 0``) and Kerr.  Returns ``(E, L_z)``.
    """
    a = _check_spin(a)
    mass = _check_mass(mass)
    h = horizon_radius(a, mass)
    if r <= h * 1.000001:
        raise ValueError("r must be outside the horizon")
    omega = circular_orbit_omega(r, a, mass, prograde)
    g_tt, g_tphi, g_phiphi = _equatorial_metric(r, a, mass)
    norm_sq = -(g_tt + 2.0 * omega * g_tphi + omega * omega * g_phiphi)
    if norm_sq <= 0:
        raise ValueError("timelike circular orbit does not exist here")
    u_t = 1.0 / math.sqrt(norm_sq)
    energy = -u_t * (g_tt + omega * g_tphi)
    momentum = u_t * (g_tphi + omega * g_phiphi)
    return energy, momentum


def circular_orbit_energy(r: float, a: float, mass: float = 1.0, prograde: bool = True) -> float:
    return circular_orbit_energy_momentum(r, a, mass, prograde)[0]


def circular_orbit_angular_momentum(r: float, a: float, mass: float = 1.0, prograde: bool = True) -> float:
    return circular_orbit_energy_momentum(r, a, mass, prograde)[1]


def orbital_efficiency(a: float, mass: float = 1.0, prograde: bool = True) -> float:
    """Radiative efficiency ``1 − E_ISCO`` of a thin disk (0.057 for a = 0)."""
    r = isco_radius(a, mass, prograde)
    return 1.0 - circular_orbit_energy(r, a, mass, prograde)


def g_factor(
    r: float,
    a: float,
    xi: float,
    mass: float = 1.0,
    prograde: bool = True,
) -> float:
    """Frequency ratio ``ν_obs/ν_emit`` for a photon hitting a circular orbit.

    ``xi = L_z/E`` is the photon's conserved impact parameter about the spin
    axis.  The result includes gravitational redshift, transverse Doppler and
    the orbital Doppler shift.  ``g > 1`` means blueshift.
    """
    a = _check_spin(a)
    mass = _check_mass(mass)
    omega = circular_orbit_omega(r, a, mass, prograde)
    g_tt, g_tphi, g_phiphi = _equatorial_metric(r, a, mass)
    norm_sq = -(g_tt + 2.0 * omega * g_tphi + omega * omega * g_phiphi)
    if norm_sq <= 0:
        raise ValueError("timelike circular orbit does not exist here")
    u_t = 1.0 / math.sqrt(norm_sq)
    denom = u_t * (1.0 - omega * xi)
    if abs(denom) < 1e-12:
        return float("inf")
    return 1.0 / denom


def beaming_factor(g: float) -> float:
    """Bolometric intensity boost ``g⁴`` (Liouville's theorem)."""
    return g**4


def disk_inner_radius(a: float, mass: float = 1.0, prograde: bool = True) -> float:
    """Default inner disk radius: the ISCO."""
    return isco_radius(a, mass, prograde)


def validate_spin(a: float) -> float:
    """Public validation helper used by UI/config code."""
    return _check_spin(a)
