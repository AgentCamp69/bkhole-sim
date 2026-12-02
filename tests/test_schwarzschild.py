import math

import pytest

from singularity.physics import schwarzschild as sch


def test_horizon_photon_sphere_isco():
    assert sch.horizon_radius() == pytest.approx(2.0)
    assert sch.photon_sphere_radius() == pytest.approx(3.0)
    assert sch.isco_radius() == pytest.approx(6.0)
    assert sch.horizon_radius(4.3e6) == pytest.approx(8.6e6)


def test_critical_impact_parameter():
    assert sch.critical_impact_parameter() == pytest.approx(3.0 * math.sqrt(3.0))
    assert sch.critical_impact_parameter(2.0) == pytest.approx(6.0 * math.sqrt(3.0))


def test_shadow_angle_matches_formula():
    r_obs = 26.0
    b = sch.critical_impact_parameter()
    expected = math.asin(b * math.sqrt(1 - 2 / r_obs) / r_obs)
    assert sch.shadow_angular_radius(r_obs) == pytest.approx(expected)
    # distant-observer limit
    assert sch.shadow_angular_radius(1e6) == pytest.approx(b / 1e6, rel=1e-5)


def test_shadow_angle_rejects_inside_photon_sphere():
    with pytest.raises(ValueError):
        sch.shadow_angular_radius(2.5)


def test_circular_orbit_specific_energy_and_momentum():
    # Known Schwarzschild ISCO values
    assert sch.circular_orbit_energy(6.0) == pytest.approx(math.sqrt(8.0) / 3.0)
    assert sch.circular_orbit_angular_momentum(6.0) == pytest.approx(2.0 * math.sqrt(3.0))
    assert sch.circular_orbit_time_dilation(6.0) == pytest.approx(math.sqrt(2.0))


def test_circular_orbit_omega_and_period():
    omega = sch.circular_orbit_omega(6.0)
    assert omega == pytest.approx(1.0 / (6.0**1.5))
    assert sch.circular_orbit_period(6.0) == pytest.approx(2.0 * math.pi / omega)


def test_static_redshift():
    with pytest.raises(ValueError):
        sch.gravitational_redshift_static(2.0)
    assert sch.gravitational_redshift_static(4.0) == pytest.approx(math.sqrt(2.0) - 1.0)
    assert sch.gravitational_redshift_static(100.0) == pytest.approx(0.01, abs=2e-4)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        sch.horizon_radius(0)
    with pytest.raises(ValueError):
        sch.circular_orbit_omega(3.0)
    with pytest.raises(ValueError):
        sch.impact_parameter_from_angle(2.0, 10.0)
    with pytest.raises(ValueError):
        sch.gravitational_redshift_static(2.0)
