import math

import numpy as np
import pytest

from singularity.physics import disk
from singularity.physics import kerr


def test_temperature_profile_peak_and_edges():
    r_in = 6.0
    t_peak = 1.0e5
    assert disk.normalized_temperature(r_in, r_in, t_peak) == pytest.approx(0.0)
    x_peak = disk.peak_temperature_radius(r_in)
    assert disk.normalized_temperature(x_peak, r_in, t_peak) == pytest.approx(t_peak)
    # declines outward
    t1 = disk.normalized_temperature(10.0, r_in, t_peak)
    t2 = disk.normalized_temperature(16.0, r_in, t_peak)
    assert t1 > t2 > 0
    # vectorized
    arr = disk.normalized_temperature(np.array([6.0, 8.0, 20.0]), r_in, t_peak)
    assert arr.shape == (3,)
    assert arr[0] == 0.0 and arr[1] > 0


def test_default_radii_use_isco():
    for a in (0.0, 0.5, 0.9):
        radii = disk.default_radii(a, outer=18.0)
        assert radii.inner == pytest.approx(kerr.isco_radius(a))
        assert radii.outer == pytest.approx(18.0)
        assert radii.inner < radii.outer


def test_efficiency_and_period():
    assert disk.radiative_efficiency(0.0) == pytest.approx(0.05719, rel=1e-4)
    assert disk.radiative_efficiency(0.9) > 0.15
    p = disk.orbital_period(6.0, 0.0)
    assert p == pytest.approx(2.0 * math.pi * 6.0**1.5)
    # physical period for a 10 solar-mass hole at 6M
    sec = disk.orbital_period_seconds(6.0, 0.0, 10.0)
    assert 0.0 < sec < 1.0


def test_blackbody_colours():
    for t in (1000, 3000, 6500, 12000, 30000):
        rgb = disk.blackbody_srgb(t)
        assert all(0.0 <= c <= 1.0 for c in rgb)
    r3000, g3000, b3000 = disk.blackbody_srgb(3000)
    r8000, g8000, b8000 = disk.blackbody_srgb(8000)
    assert r3000 > b3000
    assert b8000 >= g8000 or b8000 > 0.9
    near_white = disk.blackbody_srgb(6500)
    assert min(near_white) > 0.8


def test_disk_contrast():
    assert disk.disk_contrast(6500, 6500) == pytest.approx(1.0)
    assert disk.disk_contrast(13000, 6500) == pytest.approx(16.0)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        disk.normalized_temperature(6.0, 0.0, 1e5)
    with pytest.raises(ValueError):
        disk.normalized_temperature(6.0, 6.0, -1.0)
    with pytest.raises(ValueError):
        disk.default_temperature_for_mass(0.0)
