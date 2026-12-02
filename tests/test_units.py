import math

import pytest

from singularity.physics import constants as c
from singularity.physics import units


def test_solar_mass_geometric_radius():
    assert units.geometric_mass_m(1.0) == pytest.approx(1476.6697, rel=1e-5)
    assert units.geometric_time_s(1.0) == pytest.approx(4.92564e-6, rel=1e-5)
    assert units.schwarzschild_radius_m(1.0) == pytest.approx(2953.3394, rel=1e-5)


def test_scaling_is_linear():
    assert units.geometric_mass_m(10.0) / units.geometric_mass_m(1.0) == pytest.approx(10.0)
    assert units.geometric_time_s(1e6) / units.geometric_time_s(1.0) == pytest.approx(1e6)


def test_sgr_a_shadow_scale():
    # Sgr A* mass and distance (GRAVITY 2022 / EHT 2022 approximate values)
    mass = 4.297e6
    distance = 8.277 * c.KPC
    rs = units.schwarzschild_radius_m(mass)
    assert rs / c.AU == pytest.approx(0.0848, rel=0.01)
    # critical impact parameter 3√3 M -> angular diameter
    b = 3.0 * math.sqrt(3.0) * units.geometric_mass_m(mass)
    diameter = 2.0 * b / distance
    assert diameter / c.MICROARCSEC == pytest.approx(53.26, abs=1.5)


def test_formatting():
    assert "km" in units.format_length(1e4)
    assert "AU" in units.format_length(c.AU)
    assert "pc" in units.format_distance(c.KPC)
    assert "M☉" in units.format_mass(4.3e6)
    assert "ms" in units.format_time(1e-3)
    assert "µas" in units.format_angle(1e-10)


def test_angle_conversion():
    assert units.angular_size_rad(1.0, units.geometric_mass_m(1.0)) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        units.angular_size_rad(1.0, 0.0)


def test_invalid_mass():
    with pytest.raises(ValueError):
        units.geometric_mass_m(0)
    with pytest.raises(ValueError):
        units.geometric_time_s(-1)
