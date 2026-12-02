"""Gravitational lensing helpers and analytic shadow geometry.

The renderer computes light bending numerically on the GPU.  The functions here
provide independent reference values for the science panel, tests and the
documentation.
"""

from __future__ import annotations

import math

import numpy as np

from . import kerr as _kerr
from . import schwarzschild as _sch


def schwarzschild_deflection_angle(
    impact_parameter: float,
    mass: float = 1.0,
    samples: int = 4096,
) -> float:
    """Exact deflection angle of a Schwarzschild null geodesic.

    For an impact parameter ``b > 3√3 M`` the ray has a turning point
    ``u_max`` and the deflection is ``2 ∫₀^{u_max} du/√(1/b² − u² + 2Mu³) − π``.
    Rays with ``b ≤ b_c`` are captured and return ``inf``.

    The integral is evaluated with a substitution that removes the inverse
    square-root singularity, then Simpson's rule.  Accuracy is ~1e-7 for the
    default sample count.
    """
    if impact_parameter <= 0:
        raise ValueError("impact parameter must be positive")
    if samples < 16 or samples % 2:
        raise ValueError("samples must be an even integer ≥ 16")
    M = float(mass)
    b = float(impact_parameter)
    b_crit = _sch.critical_impact_parameter(M)
    if b <= b_crit:
        return float("inf")

    def f(u: float) -> float:
        return 1.0 / (b * b) - u * u + 2.0 * M * u**3

    # Locate the smallest positive turning point in (0, 1/(3M)).
    umax_hi = 1.0 / (3.0 * M)
    n_scan = 2048
    prev_u = 0.0
    prev_f = f(prev_u)
    lo = hi = None
    for i in range(1, n_scan + 1):
        u = umax_hi * i / n_scan
        fu = f(u)
        if fu <= 0.0:
            lo, hi = prev_u, u
            break
        prev_u, prev_f = u, fu
    if lo is None:
        raise RuntimeError("turning point not bracketed (internal error)")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    umax = 0.5 * (lo + hi)

    # u = umax sin²t removes the 1/sqrt(1 - (u/umax)²) singularity.
    t = np.linspace(0.0, 0.5 * math.pi, samples + 1)
    s2 = np.sin(t) ** 2
    u = umax * s2
    rad = 1.0 / (b * b) - u * u + 2.0 * M * u**3
    rad = np.maximum(rad, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        integrand = 2.0 * umax * np.sin(t) * np.cos(t) / np.sqrt(rad)
    # Endpoint t=π/2: both numerator and denominator vanish; use the limit.
    fp = -2.0 * umax + 6.0 * M * umax * umax
    if fp >= 0.0:
        raise RuntimeError("invalid turning point derivative")
    integrand[-1] = 2.0 * umax / math.sqrt(-fp * umax)
    h = t[1] - t[0]
    phi = h / 3.0 * (integrand[0] + integrand[-1] + 4.0 * integrand[1:-1:2].sum() + 2.0 * integrand[2:-2:2].sum())
    return 2.0 * phi - math.pi


def weak_field_deflection(impact_parameter: float, mass: float = 1.0) -> float:
    """Second-order weak-field deflection ``4M/b + 15πM²/(4b²)``."""
    b = float(impact_parameter)
    if b <= 0:
        raise ValueError("impact parameter must be positive")
    return 4.0 * mass / b + 15.0 * math.pi * mass * mass / (4.0 * b * b)


def shadow_curve(spin: float, inclination: float, mass: float = 1.0, samples: int = 512):
    """Analytic Kerr shadow curve (see :func:`kerr.bardeen_shadow_curve`)."""
    return _kerr.bardeen_shadow_curve(spin, inclination, mass, samples)


def shadow_impact_parameter(spin: float, mass: float = 1.0, inclination: float = math.pi / 2) -> float:
    """Maximum impact parameter of the shadow boundary."""
    return shadow_curve(spin, inclination, mass).b_max


def photon_ring_impact_parameters(spin: float, mass: float = 1.0) -> tuple[float, float]:
    """Impact-parameter range of the spherical photon orbits.

    These are the values where the critical curve folds in the equatorial
    (edge-on) view.  For a = 0 both are ``3√3 M``.
    """
    if spin < 1e-9:
        b = _sch.critical_impact_parameter(mass)
        return b, b
    r1, r2 = _kerr.photon_orbit_radii(spin, mass)
    xi1, _ = _kerr._photon_impact_parameters(r1, spin, mass)
    xi2, _ = _kerr._photon_impact_parameters(r2, spin, mass)
    return min(abs(xi1), abs(xi2)), max(abs(xi1), abs(xi2))


def point_mass_einstein_angle(mass: float, d_lens: float, d_source: float, d_lens_source: float) -> float:
    """Einstein-ring angle for a point lens in the weak-field limit.

    ``θ_E = √(4M D_ls/(D_l D_s))`` with all distances in the same unit as the
    geometric mass ``M = GM/c²``.  Included for educational comparisons only;
    it is not used by the ray tracer.
    """
    if min(mass, d_lens, d_source, d_lens_source) <= 0:
        raise ValueError("all arguments must be positive")
    return math.sqrt(4.0 * mass * d_lens_source / (d_lens * d_source))


# Re-exported for convenience / backwards compatibility in docs.
def __getattr__(name: str):
    if name == "critical_impact_parameter":
        return _sch.critical_impact_parameter
    raise AttributeError(name)
