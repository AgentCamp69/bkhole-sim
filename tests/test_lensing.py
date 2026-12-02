import math

import pytest

from singularity.physics import lensing
from singularity.physics import schwarzschild as sch


def reference_deflection(b, M=1.0, n=200000):
    """Independent Simpson integral over u (no substitution)."""
    import numpy as np

    bcrit = 3.0 * math.sqrt(3.0) * M
    assert b > bcrit
    # Find the turning point by bisection.
    lo, hi = 0.0, 1.0 / (3.0 * M)
    f = lambda u: 1.0 / (b * b) - u * u + 2.0 * M * u**3
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    umax = 0.5 * (lo + hi)
    t = np.linspace(0, math.pi / 2, n + 1)
    u = umax * np.sin(t) ** 2
    rad = 1.0 / (b * b) - u * u + 2.0 * M * u**3
    rad = np.maximum(rad, 0)
    integ = 2.0 * umax * np.sin(t) * np.cos(t) / np.sqrt(rad)
    fp = -2.0 * umax + 6.0 * M * umax**2
    integ[-1] = 2.0 * umax / math.sqrt(-fp * umax)
    h = t[1] - t[0]
    phi = h / 3.0 * (integ[0] + integ[-1] + 4 * integ[1:-1:2].sum() + 2 * integ[2:-2:2].sum())
    return 2 * phi - math.pi


@pytest.mark.parametrize("b", [5.5, 10.0, 30.0, 100.0])
def test_deflection_against_independent_integral(b):
    got = lensing.schwarzschild_deflection_angle(b, samples=8192)
    ref = reference_deflection(b, n=20000)
    assert got == pytest.approx(ref, rel=2e-4)


def test_weak_field_limit():
    b = 2000.0
    exact = lensing.schwarzschild_deflection_angle(b, samples=2048)
    weak = 4.0 / b
    assert exact == pytest.approx(weak, rel=2e-3)
    assert lensing.weak_field_deflection(100.0) == pytest.approx(0.041178, rel=1e-4)


def test_capture_returns_infinity():
    bcrit = sch.critical_impact_parameter()
    assert math.isinf(lensing.schwarzschild_deflection_angle(bcrit))
    assert math.isinf(lensing.schwarzschild_deflection_angle(bcrit - 0.1))


def test_shadow_impact_parameters():
    assert lensing.shadow_impact_parameter(0.0) == pytest.approx(3.0 * math.sqrt(3.0))
    b_min, b_max = lensing.photon_ring_impact_parameters(0.9)
    assert b_min == pytest.approx(2.8444213968, rel=1e-6)
    assert b_max == pytest.approx(6.8323192363, rel=1e-6)


def test_einstein_angle():
    # A 10 M_sun lens at 1 kpc with a source at 2 kpc; all lengths in metres.
    from singularity.physics import constants as c
    from singularity.physics import units

    M = units.geometric_mass_m(10.0)
    theta = lensing.point_mass_einstein_angle(M, 1 * c.KPC, 2 * c.KPC, 1 * c.KPC)
    assert theta > 0
    assert theta / c.MICROARCSEC == pytest.approx(math.sqrt(4 * M * (1 * c.KPC) / ((1 * c.KPC) * (2 * c.KPC))) * 1e6 * 180 * 3600 / math.pi, rel=1e-6)
