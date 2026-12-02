import math

import numpy as np
import pytest

from singularity.physics import geodesics as geo
from singularity.physics import kerr, lensing


def _ray(alpha, beta, spin, r_obs=60.0):
    pos = np.array([r_obs, 0.0, 0.0])
    d = np.array([-1.0, alpha / r_obs, beta / r_obs])
    d /= np.linalg.norm(d)
    return pos, d


def _trace_alpha(alpha, spin, beta=0.0, r_obs=60.0, **kw):
    pos, d = _ray(alpha, beta, spin, r_obs)
    return geo.trace_kerr(
        pos,
        d,
        spin,
        step_scale=kw.pop("step_scale", 0.035),
        max_steps=kw.pop("max_steps", 20000),
        escape_radius=kw.pop("escape_radius", 150.0),
        record=False,
        disk_inner=100.0,
        disk_outer=101.0,
        **kw,
    )


def test_hamiltonian_initial_and_conservation():
    for a in (0.0, 0.5, 0.9):
        pos, d = _ray(8.0, 2.0, a)
        p, E = geo.initial_state_kerr(pos, d, a)
        assert E > 0
        assert abs(geo.hamiltonian(pos, p, a, E)) < 1e-12
        t = geo.trace_kerr(pos, d, a, step_scale=0.03, escape_radius=100.0, record=True)
        assert abs(t.h_initial) < 1e-12
        assert abs(t.h_final) < 1e-6
        assert np.all(np.isfinite(t.points))
        assert np.all(t.radii > 0)


def test_kerr_shadow_matches_bardeen_at_finite_radius():
    # The observer's local angle differs from the asymptotic impact parameter
    # by the static-frame factor sqrt(1 - 2M/r) (to leading order at r = 60M).
    r_obs = 60.0
    factor = 1.0 / math.sqrt(1.0 - 2.0 / r_obs)

    def boundary(spin, lo, hi):
        f_lo = _trace_alpha(lo, spin).fate
        f_hi = _trace_alpha(hi, spin).fate
        assert f_lo != f_hi, (lo, hi, f_lo, f_hi)
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            if _trace_alpha(mid, spin).fate == f_lo:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    # a = 0: circular shadow at 3√3 M
    a0_edge = boundary(0.0, 5.0, 5.4)
    b0 = r_obs * math.sin(math.atan(a0_edge / r_obs)) * factor
    assert b0 == pytest.approx(3.0 * math.sqrt(3.0), rel=0.006)

    # a = 0.5: two edges, compare with the analytic critical curve
    left = boundary(0.5, -6.3, -5.8)
    right = boundary(0.5, 3.8, 4.3)
    b_left = r_obs * math.sin(math.atan(abs(left) / r_obs)) * factor
    b_right = r_obs * math.sin(math.atan(right / r_obs)) * factor
    assert b_left == pytest.approx(6.1381557646, rel=0.01)
    assert b_right == pytest.approx(4.0962666259, rel=0.01)

    # a = 0.9: strongly asymmetric D-shaped shadow
    left9 = boundary(0.9, -6.9, -6.6)
    right9 = boundary(0.9, 2.6, 2.9)
    b_left9 = r_obs * math.sin(math.atan(abs(left9) / r_obs)) * factor
    b_right9 = r_obs * math.sin(math.atan(right9 / r_obs)) * factor
    assert b_left9 == pytest.approx(6.8323192363, rel=0.012)
    assert b_right9 == pytest.approx(2.8444213968, rel=0.012)
    assert left9 < -5.0
    assert right9 < 3.5


def test_schwarzschild_planar_capture_and_escape():
    pos = np.array([30.0, 0.0, 0.0])
    inward = np.array([-1.0, 0.0, 0.0])
    t = geo.trace_schwarzschild(pos, inward, step=0.02, escape_radius=100.0)
    assert t.fate == "captured"
    assert t.closest_radius <= 2.05

    pos = np.array([30.0, 0.0, 0.0])
    outward = np.array([1.0, 0.0, 0.0])
    t = geo.trace_schwarzschild(pos, outward, step=0.02, escape_radius=100.0)
    assert t.fate == "escaped"
    assert t.deflection == pytest.approx(0.0, abs=1e-9)

    # impact parameter just above the critical value escapes; just below is captured
    bcrit = 3.0 * math.sqrt(3.0)
    d = np.array([-1.0, bcrit * 1.02 / 30.0, 0.0])
    d /= np.linalg.norm(d)
    t = geo.trace_schwarzschild(np.array([30.0, 0.0, 0.0]), d, step=0.015, max_steps=20000, escape_radius=120.0)
    assert t.fate in ("escaped", "budget")

    d = np.array([-1.0, bcrit * 0.8 / 30.0, 0.0])
    d /= np.linalg.norm(d)
    t = geo.trace_schwarzschild(np.array([30.0, 0.0, 0.0]), d, step=0.015, max_steps=20000, escape_radius=120.0)
    assert t.fate == "captured"


def test_schwarzschild_planar_matches_kerr_at_a0():
    b = 10.0
    pos = np.array([100.0, 0.0, 0.0])
    d = np.array([-1.0, b / 100.0, 0.0])
    d /= np.linalg.norm(d)
    ts = geo.trace_schwarzschild(pos, d, step=0.02, escape_radius=250.0)
    tk = geo.trace_kerr(
        pos,
        d,
        0.0,
        step_scale=0.025,
        escape_radius=250.0,
        record=False,
        disk_inner=100.0,
        disk_outer=101.0,
    )
    assert ts.fate == tk.fate == "escaped"
    assert ts.deflection == pytest.approx(tk.deflection, rel=1e-3)
    # Analytic deflection from infinity differs by O(M/r_obs).
    assert ts.deflection == pytest.approx(lensing.schwarzschild_deflection_angle(b), rel=0.02)


def test_disk_hit_reports_redshift():
    pos = np.array([26.0, 0.0, 6.0])
    target = np.array([8.0, 0.0, 0.0])
    d = target - pos
    d /= np.linalg.norm(d)
    t = geo.trace_kerr(
        pos,
        d,
        0.0,
        step_scale=0.02,
        escape_radius=120.0,
        disk_inner=6.0,
        disk_outer=18.0,
    )
    assert t.disk_hit is not None
    assert 6.0 <= t.disk_hit.radius <= 18.0
    assert math.isfinite(t.disk_hit.g)
    assert t.disk_hit.g > 0

    # Kerr: a ray aimed at the prograde disk of a spinning hole
    t2 = geo.trace_kerr(
        pos,
        d,
        0.9,
        step_scale=0.02,
        escape_radius=120.0,
        disk_inner=2.32,
        disk_outer=18.0,
    )
    assert t2.disk_hit is not None
    assert t2.disk_hit.radius >= 2.32
    assert math.isfinite(t2.disk_hit.g)


def test_ergosphere_camera_rejected():
    with pytest.raises(ValueError):
        geo.trace_kerr(np.array([1.5, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0]), 0.99)


def test_invalid_direction():
    with pytest.raises(ValueError):
        geo.trace_kerr(np.array([20.0, 0.0, 0.0]), np.zeros(3), 0.5)
