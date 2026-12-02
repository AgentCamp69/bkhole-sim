import math

import pytest

from singularity.physics import kerr


def test_horizon_and_ergosphere():
    assert kerr.horizon_radius(0.0) == pytest.approx(2.0)
    assert kerr.horizon_radius(0.5) == pytest.approx(1.8660254037844386)
    assert kerr.horizon_radius(0.9) == pytest.approx(1.4358898943540674)
    assert kerr.horizon_radius(1.0) == pytest.approx(1.0)
    assert kerr.ergosphere_equatorial(0.9) == pytest.approx(2.0)
    assert kerr.ergosphere_radius(math.pi / 2, 0.9) == pytest.approx(2.0)
    assert kerr.ergosphere_radius(0.0, 0.9) == pytest.approx(1.0 + math.sqrt(1 - 0.81))


def test_isco_known_values():
    assert kerr.isco_radius(0.0) == pytest.approx(6.0)
    assert kerr.isco_radius(0.5) == pytest.approx(4.233002652377033)
    assert kerr.isco_radius(0.5, prograde=False) == pytest.approx(7.55457849406064)
    assert kerr.isco_radius(0.9) == pytest.approx(2.320883041581607)
    assert kerr.isco_radius(0.9, prograde=False) == pytest.approx(8.71735705146551)
    assert kerr.isco_radius(1.0) == pytest.approx(1.0)
    assert kerr.isco_radius(1.0, prograde=False) == pytest.approx(9.0)


def test_photon_orbits():
    assert kerr.photon_orbit_radii(0.0) == (pytest.approx(3.0), pytest.approx(3.0))
    pro, retro = kerr.photon_orbit_radii(0.9)
    assert pro == pytest.approx(1.557854628542642)
    assert retro == pytest.approx(3.910267938024995)
    assert pro < retro
    # prograde photon orbit approaches the horizon in the extremal limit
    assert kerr.photon_orbit_radii(1.0) == (pytest.approx(1.0), pytest.approx(4.0))


def test_spin_bounds():
    for bad in (-0.01, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            kerr.horizon_radius(bad)
    with pytest.raises(ValueError):
        kerr.isco_radius(-0.1)
    assert kerr.validate_spin(0.998) == 0.998


def test_zamo_matches_horizon_angular_velocity():
    for a in (0.0, 0.4, 0.9, 0.998):
        r = kerr.horizon_radius(a)
        assert kerr.zamo_angular_velocity(r, a) == pytest.approx(kerr.angular_velocity_horizon(a), rel=1e-9)


def test_circular_orbit_energy_schwarzschild_limit():
    e, l = kerr.circular_orbit_energy_momentum(6.0, 0.0)
    assert e == pytest.approx(math.sqrt(8.0) / 3.0)
    assert l == pytest.approx(2.0 * math.sqrt(3.0))
    # energy should decrease with spin and efficiency should rise
    e9, _ = kerr.circular_orbit_energy_momentum(kerr.isco_radius(0.9), 0.9)
    assert e9 < e
    assert kerr.orbital_efficiency(0.9) > kerr.orbital_efficiency(0.0)
    assert kerr.orbital_efficiency(0.0) == pytest.approx(0.0571909584, rel=1e-6)


def test_g_factor_schwarzschild_reference():
    # At the Schwarzschild ISCO with the prograde critical photon impact
    # parameter, the total shift is a mild redshift.
    g = kerr.g_factor(6.0, 0.0, 2.0 * math.sqrt(3.0))
    assert 0.8 < g < 1.0
    assert g == pytest.approx(0.925171885962227, rel=1e-9)


def test_shadow_curve_schwarzschild_circle():
    sc = kerr.bardeen_shadow_curve(0.0, math.pi / 2)
    assert sc.b_max == pytest.approx(3.0 * math.sqrt(3.0))
    assert sc.b_min == pytest.approx(3.0 * math.sqrt(3.0))
    radii = (sc.alpha**2 + sc.beta**2) ** 0.5
    assert radii.min() == pytest.approx(3.0 * math.sqrt(3.0), rel=1e-6)
    assert radii.max() == pytest.approx(3.0 * math.sqrt(3.0), rel=1e-6)


def test_shadow_asymmetry_increases_with_spin():
    extents = []
    for a in (0.0, 0.5, 0.9, 0.998):
        sc = kerr.bardeen_shadow_curve(a, math.pi / 2)
        lo, hi = sc.alpha_range
        extents.append(hi - abs(lo))
    assert extents[0] == pytest.approx(0.0, abs=1e-9)
    assert extents[1] > 0.5
    assert extents[2] > extents[1]
    assert extents[3] > extents[2]


def test_shadow_curve_rejects_invalid_inclination():
    with pytest.raises(ValueError):
        kerr.bardeen_shadow_curve(0.5, -0.1)
    with pytest.raises(ValueError):
        kerr.bardeen_shadow_curve(0.5, math.pi + 0.1)
