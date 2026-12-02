"""Reference null-geodesic integrators (CPU, double precision).

These implementations mirror the GLSL ray tracer and are used by the scientific
overlay, click-to-trace inspection and the validation suite.  They are not on
the real-time rendering path.

Units are geometric with ``M = 1``; multiply lengths by ``GM/c²`` for SI.
Kerr rays are integrated in Cartesian Kerr–Schild coordinates, which are
horizon-penetrating.  Schwarzschild rays use the exact planar Binet equation.

Both tracers return a :class:`RayTrace` containing the sampled world-space path
and diagnostic quantities.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import kerr as _kerr


# ---------------------------------------------------------------------------
# Kerr–Schild geometry (M = 1)
# ---------------------------------------------------------------------------


def ks_radius(position: np.ndarray, spin: float) -> float:
    """Boyer–Lindquist ``r`` from Cartesian Kerr–Schild coordinates (M=1)."""
    x, y, z = position
    a2 = spin * spin
    A = x * x + y * y + z * z
    b = A - a2
    s = 0.5 * (b + math.sqrt(max(0.0, b * b + 4.0 * a2 * z * z)))
    return math.sqrt(max(s, 1e-14))


def ks_geometry(position: np.ndarray, spin: float):
    """Return ``(r, D, W, f, l)`` for the Kerr–Schild metric at ``position``."""
    x, y, z = position
    a = spin
    a2 = a * a
    A = x * x + y * y + z * z
    b = A - a2
    s = 0.5 * (b + math.sqrt(max(0.0, b * b + 4.0 * a2 * z * z)))
    r = math.sqrt(max(s, 1e-14))
    r2 = r * r
    D = r2 * r2 + a2 * z * z
    W = r2 + a2
    f = 2.0 * r2 * r / D
    l = np.array(
        [
            (r * x + a * y) / W,
            (r * y - a * x) / W,
            z / r,
        ]
    )
    return r, D, W, f, l


def ks_metric(position: np.ndarray, spin: float) -> np.ndarray:
    """Full covariant Kerr–Schild metric (4×4, signature −+++)."""
    _, _, _, f, l = ks_geometry(position, spin)
    g = np.zeros((4, 4))
    g[0, 0] = -1.0 + f
    g[0, 1:] = f * l
    g[1:, 0] = f * l
    g[1:, 1:] = np.eye(3) + f * np.outer(l, l)
    return g


def ks_rhs(position: np.ndarray, momentum: np.ndarray, spin: float):
    """Right-hand side of the Kerr–Schild Hamiltonian equations (E = 1).

    Returns ``(dx/dλ, dp/dλ, r, f, l, S)`` where ``S = E + l·p``.
    """
    x, y, z = position
    a = spin
    a2 = a * a
    r, D, W, f, l = ks_geometry(position, spin)
    r2 = r * r
    r3 = r2 * r
    dr = np.array(
        [
            r3 * x / D,
            r3 * y / D,
            z * r * (r2 + a2) / D,
        ]
    )
    dD = 4.0 * r3 * dr + np.array([0.0, 0.0, 2.0 * a2 * z])
    df = 2.0 * (3.0 * r2 * D * dr - r3 * dD) / (D * D)

    S = float(np.dot(l, momentum)) + 1.0

    # ∂l_j/∂x_i
    dl = np.empty((3, 3))
    for i in range(3):
        ei = np.zeros(3)
        ei[i] = 1.0
        dW = 2.0 * r * dr[i]
        dl[i, 0] = (
            (dr[i] * x + r * ei[0] + a * ei[1]) * W - (r * x + a * y) * dW
        ) / (W * W)
        dl[i, 1] = (
            (dr[i] * y + r * ei[1] - a * ei[0]) * W - (r * y - a * x) * dW
        ) / (W * W)
        dl[i, 2] = (ei[2] * r - z * dr[i]) / r2
    dL = dl @ momentum

    dx = momentum - f * S * l
    dp = 0.5 * S * S * df + f * S * dL
    return dx, dp, r, f, l, S


def hamiltonian(position: np.ndarray, momentum: np.ndarray, spin: float, energy: float = 1.0) -> float:
    """Constraint value ``H = ½(−E² + |p|² − fS²)``; zero for null rays."""
    _, _, _, f, l = ks_geometry(position, spin)
    S = energy + float(np.dot(l, momentum))
    return 0.5 * (-energy * energy + float(np.dot(momentum, momentum)) - f * S * S)


def static_tetrad(position: np.ndarray, spin: float) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal tetrad of a static observer at ``position``.

    Returns ``(u, e)`` with ``u`` a future-pointing unit timelike 4-vector and
    ``e`` a 3×4 array of unit spacelike vectors, all orthogonal.
    """
    g = ks_metric(position, spin)
    if g[0, 0] >= 0.0:
        raise ValueError("static observer does not exist inside the ergosphere")
    u = np.zeros(4)
    u[0] = 1.0 / math.sqrt(-g[0, 0])
    basis: list[np.ndarray] = []
    for i in range(3):
        v = np.zeros(4)
        v[i + 1] = 1.0
        # project out the timelike component: v + g(v,u) u
        v = v + float(g[i + 1] @ u) * u
        for w in basis:
            v = v - float(v @ g @ w) * w
        norm = math.sqrt(max(float(v @ g @ v), 1e-14))
        basis.append(v / norm)
    return u, np.array(basis)


def initial_state_kerr(position: np.ndarray, direction: np.ndarray, spin: float):
    """Initial ``(p_i, E)`` for a camera ray, using the static tetrad."""
    d = np.asarray(direction, dtype=float)
    n = np.linalg.norm(d)
    if n < 1e-12:
        raise ValueError("direction must be non-zero")
    d = d / n
    u, e = static_tetrad(position, spin)
    p4 = u.copy()
    for i in range(3):
        p4 += d[i] * e[i]
    p_low = ks_metric(position, spin) @ p4
    E = -p_low[0]
    if E <= 0:
        raise ValueError("photon energy must be positive")
    p4 = p4 / E
    p_low = ks_metric(position, spin) @ p4
    return p_low[1:].copy(), -p_low[0]


# ---------------------------------------------------------------------------
# Ray trace result types
# ---------------------------------------------------------------------------


@dataclass
class DiskHit:
    position: np.ndarray
    radius: float
    azimuth: float
    xi: float
    g: float

    @property
    def observed_temperature_factor(self) -> float:
        return self.g


@dataclass
class RayTrace:
    points: np.ndarray
    radii: np.ndarray
    momenta: np.ndarray | None
    fate: str
    steps: int
    closest_radius: float
    total_phase: float
    deflection: float
    h_initial: float
    h_final: float
    energy: float
    angular_momentum: float
    disk_hit: DiskHit | None
    initial_direction: np.ndarray
    final_direction: np.ndarray
    model: str
    exit_radius: float = 0.0
    meta: dict = field(default_factory=dict)

    @property
    def windings(self) -> float:
        """Approximate number of complete orbits around the hole."""
        return self.total_phase / (2.0 * math.pi)

    @property
    def captured(self) -> bool:
        return self.fate == "captured"


# ---------------------------------------------------------------------------
# Kerr integration
# ---------------------------------------------------------------------------


def _rk4_step(x: np.ndarray, p: np.ndarray, h: float, spin: float):
    k1x, k1p, *_ = ks_rhs(x, p, spin)
    k2x, k2p, *_ = ks_rhs(x + 0.5 * h * k1x, p + 0.5 * h * k1p, spin)
    k3x, k3p, *_ = ks_rhs(x + 0.5 * h * k2x, p + 0.5 * h * k2p, spin)
    k4x, k4p, *_ = ks_rhs(x + h * k3x, p + h * k3p, spin)
    return (
        x + (h / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x),
        p + (h / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p),
    )


def trace_kerr(
    position: np.ndarray,
    direction: np.ndarray,
    spin: float,
    *,
    step_scale: float = 0.045,
    max_steps: int = 12000,
    escape_radius: float = 120.0,
    disk_inner: float | None = None,
    disk_outer: float | None = None,
    disk_prograde: bool = True,
    record: bool = True,
) -> RayTrace:
    """Integrate a Kerr null geodesic from ``position`` along ``direction``.

    ``position`` and ``direction`` are in the camera's local frame / KS world
    coordinates.  The camera must be outside the ergosphere.  The result is a
    sampled path in geometric units (M = 1).
    """
    spin = _kerr.validate_spin(spin)
    x = np.asarray(position, dtype=float).copy()
    d = np.asarray(direction, dtype=float).copy()
    norm = float(np.linalg.norm(d))
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError("direction must be a finite non-zero vector")
    d /= norm
    p, energy = initial_state_kerr(x, d, spin)
    h0 = hamiltonian(x, p, spin, energy)
    horizon = _kerr.horizon_radius(spin, 1.0)

    if disk_inner is None:
        disk_inner = _kerr.isco_radius(spin, 1.0, disk_prograde)
    if disk_outer is None:
        disk_outer = 18.0

    points: list[np.ndarray] = []
    momenta: list[np.ndarray] = []
    radii: list[float] = []
    if record:
        points.append(x.copy())
        momenta.append(p.copy())
        radii.append(ks_radius(x, spin))

    r = ks_radius(x, spin)
    closest = r
    total_phase = 0.0
    disk_hit: DiskHit | None = None
    fate = "budget"
    steps = 0
    h_final = h0
    prev_n = x / max(np.linalg.norm(x), 1e-12)
    last_tangent = d.copy()
    z_prev = float(x[2])

    for step in range(1, max_steps + 1):
        r = ks_radius(x, spin)
        h = step_scale * min(max(r, 0.12), 20.0)
        # The photon region is where truncation error accumulates fastest.
        if r < 6.0:
            h = min(h, step_scale * 2.0)
        # Slow down close to the disk so crossings and turbulence stay clean.
        if abs(x[2]) < 0.35:
            h = min(h, 0.05)
        x_new, p_new = _rk4_step(x, p, h, spin)
        steps = step

        # Disk-plane crossing (z = 0).  Linear interpolation is enough for the
        # diagnostic hit; the GPU uses cubic Hermite interpolation.
        z_new = float(x_new[2])
        if z_prev * z_new < 0.0:
            t = z_prev / (z_prev - z_new)
            hit_pos = x + t * (x_new - x)
            r_hit = ks_radius(hit_pos, spin)
            if disk_inner * 1.0001 <= r_hit <= disk_outer:
                if disk_hit is None:
                    xi = (hit_pos[0] * p[1] - hit_pos[1] * p[0]) / energy
                    try:
                        g = _kerr.g_factor(r_hit, spin, xi, 1.0, disk_prograde)
                    except ValueError:
                        g = float("nan")
                    disk_hit = DiskHit(
                        position=hit_pos.copy(),
                        radius=float(r_hit),
                        azimuth=float(math.atan2(hit_pos[1], hit_pos[0])),
                        xi=float(xi),
                        g=float(g),
                    )
        z_prev = z_new

        # Phase swept around the hole.
        n_new = x_new / max(np.linalg.norm(x_new), 1e-12)
        cosang = float(np.clip(np.dot(prev_n, n_new), -1.0, 1.0))
        total_phase += math.acos(cosang)
        prev_n = n_new

        x, p = x_new, p_new
        r = ks_radius(x, spin)
        closest = min(closest, r)
        if record:
            points.append(x.copy())
            momenta.append(p.copy())
            radii.append(r)

        if r <= horizon * 1.0005 or r < 0.05:
            fate = "captured"
            last_tangent = x / max(np.linalg.norm(x), 1e-12)
            break
        if r > escape_radius:
            # Only escape if moving outward; otherwise we're still falling in.
            dx, _, *_ = ks_rhs(x, p, spin)
            if float(np.dot(dx, x)) > 0.0:
                fate = "escaped"
                last_tangent = dx / max(np.linalg.norm(dx), 1e-12)
                break
        if step == max_steps:
            dx, _, *_ = ks_rhs(x, p, spin)
            last_tangent = dx / max(np.linalg.norm(dx), 1e-12)

    h_final = hamiltonian(x, p, spin, energy)
    if record:
        pts = np.asarray(points)
        moms = np.asarray(momenta)
        rads = np.asarray(radii)
    else:
        pts = np.asarray([x])
        moms = None
        rads = np.asarray([r])

    if fate == "escaped":
        # Bending between the initial local direction and the asymptotic one.
        deflection = math.acos(float(np.clip(np.dot(d, last_tangent), -1.0, 1.0)))
    else:
        deflection = float("nan")

    xi = (x[0] * p[1] - x[1] * p[0]) / energy
    return RayTrace(
        points=pts,
        radii=rads,
        momenta=moms,
        fate=fate,
        steps=steps,
        closest_radius=float(closest),
        total_phase=float(total_phase),
        deflection=deflection,
        h_initial=float(h0),
        h_final=float(h_final),
        energy=float(energy),
        angular_momentum=float(xi),
        disk_hit=disk_hit,
        initial_direction=d,
        final_direction=last_tangent,
        model="kerr",
        exit_radius=float(np.linalg.norm(x)),
        meta={"spin": spin, "horizon": horizon, "disk_inner": disk_inner, "disk_outer": disk_outer},
    )


# ---------------------------------------------------------------------------
# Schwarzschild planar integration (exact Binet equation)
# ---------------------------------------------------------------------------


def _schwarzschild_binet_derivs(u: float, du: float, mass: float = 1.0) -> tuple[float, float]:
    return du, -u + 3.0 * mass * u * u


def trace_schwarzschild(
    position: np.ndarray,
    direction: np.ndarray,
    *,
    mass: float = 1.0,
    step: float = 0.03,
    max_steps: int = 6000,
    escape_radius: float = 120.0,
    disk_inner: float | None = None,
    disk_outer: float | None = None,
    disk_prograde: bool = True,
    record: bool = True,
) -> RayTrace:
    """Trace a Schwarzschild null geodesic with the planar Binet equation."""
    pos = np.asarray(position, dtype=float)
    r0 = float(np.linalg.norm(pos))
    if r0 <= 3.0 * mass:
        raise ValueError("camera must be outside the photon sphere")
    e1 = pos / r0
    d = np.asarray(direction, dtype=float)
    norm = float(np.linalg.norm(d))
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError("direction must be a finite non-zero vector")
    d = d / norm
    d_r = float(np.dot(d, e1))
    d_perp = d - d_r * e1
    sin_alpha = float(np.linalg.norm(d_perp))

    if sin_alpha < 1e-9:
        # Radial ray: either straight in or straight out.
        if d_r < 0:
            pts = np.asarray([pos * (1 - t) for t in np.linspace(0, 1, 64)])
            return RayTrace(
                points=pts,
                radii=np.linalg.norm(pts, axis=1),
                momenta=None,
                fate="captured",
                steps=1,
                closest_radius=2.0 * mass,
                total_phase=0.0,
                deflection=float("nan"),
                h_initial=0.0,
                h_final=0.0,
                energy=1.0,
                angular_momentum=0.0,
                disk_hit=None,
                initial_direction=d,
                final_direction=d,
                model="schwarzschild",
            )
        far = np.asarray([pos + d * t for t in np.linspace(0, escape_radius * 2, 64)])
        return RayTrace(
            points=far,
            radii=np.linalg.norm(far, axis=1),
            momenta=None,
            fate="escaped",
            steps=1,
            closest_radius=r0,
            total_phase=0.0,
            deflection=0.0,
            h_initial=0.0,
            h_final=0.0,
            energy=1.0,
            angular_momentum=0.0,
            disk_hit=None,
            initial_direction=d,
            final_direction=d,
            model="schwarzschild",
        )

    e2 = d_perp / sin_alpha
    # Coordinate angle ψ: sin α = sin ψ √(1 − 2M/r).
    sin_psi = min(1.0, sin_alpha / math.sqrt(max(1e-12, 1.0 - 2.0 * mass / r0)))
    # ψ is measured from the outward radial direction; it is > π/2 for an
    # inward-going ray, so cos ψ carries the sign of the radial component.
    cos_psi = math.copysign(math.sqrt(max(0.0, 1.0 - sin_psi * sin_psi)), d_r)
    if abs(d_r) < 1e-12:
        cos_psi = 0.0
    u = 1.0 / r0
    du = -u * (cos_psi / max(sin_psi, 1e-12))
    phi = 0.0

    n_hat = np.array([0.0, 0.0, 1.0])
    A = float(np.dot(n_hat, e1))
    B = float(np.dot(n_hat, e2))
    b = r0 * sin_psi
    xi = b * float(np.dot(np.cross(e1, e2), n_hat))

    if disk_inner is None:
        disk_inner = 6.0 * mass
    if disk_outer is None:
        disk_outer = 18.0 * mass

    points: list[np.ndarray] = []
    radii: list[float] = []
    closest = r0
    total_phase = 0.0
    disk_hit: DiskHit | None = None
    fate = "budget"

    def radius_at(uu: float) -> float:
        return 1.0 / max(uu, 1e-12)

    def point_at(uu: float, pp: float) -> np.ndarray:
        rr = radius_at(uu)
        return rr * (math.cos(pp) * e1 + math.sin(pp) * e2)

    if record:
        points.append(point_at(u, phi))
        radii.append(1.0 / u)

    prev_f = A * math.cos(phi) + B * math.sin(phi)
    for step_i in range(1, max_steps + 1):
        # Smaller steps near the photon sphere (u = 1/(3M)).
        dphi = step * (0.28 + min(1.2, 9.0 * abs(1.0 - 3.0 * mass * u)))
        k1u, k1d = _schwarzschild_binet_derivs(u, du, mass)
        k2u, k2d = _schwarzschild_binet_derivs(u + 0.5 * dphi * k1u, du + 0.5 * dphi * k1d, mass)
        k3u, k3d = _schwarzschild_binet_derivs(u + 0.5 * dphi * k2u, du + 0.5 * dphi * k2d, mass)
        k4u, k4d = _schwarzschild_binet_derivs(u + dphi * k3u, du + dphi * k3d, mass)
        u_new = u + (dphi / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u)
        du_new = du + (dphi / 6.0) * (k1d + 2.0 * k2d + 2.0 * k3d + k4d)
        phi_new = phi + dphi
        f_new = A * math.cos(phi_new) + B * math.sin(phi_new)
        if prev_f * f_new < 0.0:
            # Linear interpolation in φ; adequate for a diagnostic hit.
            tc = prev_f / (prev_f - f_new)
            phi_c = phi + tc * dphi
            u_c = u + tc * (u_new - u)
            rr = 1.0 / max(u_c, 1e-12)
            if disk_inner * 1.0001 <= rr <= disk_outer:
                pp = point_at(u_c, phi_c)
                if disk_hit is None:
                    try:
                        g = _kerr.g_factor(rr, 0.0, xi, mass, disk_prograde)
                    except ValueError:
                        g = float("nan")
                    disk_hit = DiskHit(
                        position=pp,
                        radius=float(rr),
                        azimuth=float(math.atan2(pp[1], pp[0])),
                        xi=float(xi),
                        g=float(g),
                    )
        prev_f = f_new
        u, du, phi = u_new, du_new, phi_new
        total_phase = abs(phi)

        if u <= 0.0 or u >= 1.0 / (2.0 * mass):
            fate = "captured"
            rnow = 2.0 * mass
            break
        rnow = radius_at(u)
        closest = min(closest, rnow)
        if record:
            points.append(point_at(u, phi))
            radii.append(rnow)
        if rnow > escape_radius and du < 0.0:
            fate = "escaped"
            break
        if step_i == max_steps:
            fate = "budget"

    if fate == "escaped":
        # dP/dφ = r' e_r + r e_φ, with r = 1/u and r' = −u'/u².
        r_now = 1.0 / max(u, 1e-12)
        rp = -du / max(u * u, 1e-12)
        dpos = (
            (rp * math.cos(phi) - r_now * math.sin(phi)) * e1
            + (rp * math.sin(phi) + r_now * math.cos(phi)) * e2
        )
        final_dir = dpos / max(np.linalg.norm(dpos), 1e-12)
        deflection = math.acos(float(np.clip(np.dot(d, final_dir), -1.0, 1.0)))
    else:
        final_dir = d
        deflection = float("nan")

    pts = np.asarray(points) if points else np.asarray([point_at(u, phi)])
    if fate == "captured":
        # Add a final point at the horizon for a clean overlay.
        pts = np.vstack([pts, 2.0 * mass * np.array([math.cos(phi), math.sin(phi)]) @ np.vstack([e1, e2])])

    return RayTrace(
        points=pts,
        radii=np.linalg.norm(pts, axis=1),
        momenta=None,
        fate=fate,
        steps=max_steps if fate == "budget" else len(points),
        closest_radius=float(closest),
        total_phase=float(total_phase),
        deflection=deflection,
        h_initial=0.0,
        h_final=0.0,
        energy=1.0,
        angular_momentum=float(xi),
        disk_hit=disk_hit,
        initial_direction=d,
        final_direction=final_dir,
        model="schwarzschild",
        exit_radius=float(np.linalg.norm(pts[-1])),
        meta={"mass": mass, "impact_parameter": b, "disk_inner": disk_inner, "disk_outer": disk_outer},
    )


def trace_ray(
    model: str,
    position: np.ndarray,
    direction: np.ndarray,
    spin: float = 0.0,
    **kwargs,
) -> RayTrace:
    """Dispatch to the Schwarzschild or Kerr reference tracer."""
    if model.lower() in ("schwarzschild", "schwarz", "nonrotating"):
        return trace_schwarzschild(position, direction, **kwargs)
    if model.lower() in ("kerr", "rotating"):
        return trace_kerr(position, direction, spin=spin, **kwargs)
    raise ValueError(f"unknown model {model!r}")
