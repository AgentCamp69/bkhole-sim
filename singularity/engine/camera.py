"""Observer camera for the ray tracer and the science overlay.

The camera is a static observer in Boyer–Lindquist coordinates.  Its screen is
an orthonormal local frame: screen-right is +φ, screen-up is north (−θ) and the
optical axis points at the hole.  The same projection is used by the GLSL
shader, the overlay and click-to-trace, so the three cannot drift apart.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..physics import kerr, lensing


@dataclass
class OrbitCamera:
    distance: float = 27.0
    inclination: float = 82.0  # degrees from +z
    azimuth: float = 24.0  # degrees
    fov: float = 42.0  # vertical, degrees
    yaw: float = 0.0  # degrees, positive right
    pitch: float = 0.0  # degrees, positive up
    aspect: float = 16.0 / 9.0

    def bl(self) -> tuple[float, float, float]:
        return (
            float(self.distance),
            math.radians(self.inclination),
            math.radians(self.azimuth),
        )

    def world_position(self, spin: float = 0.0) -> np.ndarray:
        r, th, ph = self.bl()
        st, ct = math.sin(th), math.cos(th)
        return np.array(
            [
                (r * math.cos(ph) - spin * math.sin(ph)) * st,
                (r * math.sin(ph) + spin * math.cos(ph)) * st,
                r * ct,
            ],
            dtype=float,
        )

    def ks_point(self, r: float, theta: float, phi: float, spin: float = 0.0) -> np.ndarray:
        """A Boyer–Lindquist point in Cartesian Kerr–Schild coordinates."""
        st, ct = math.sin(theta), math.cos(theta)
        cp, sp = math.cos(phi), math.sin(phi)
        return np.array(
            [
                (r * cp - spin * sp) * st,
                (r * sp + spin * cp) * st,
                r * ct,
            ],
            dtype=float,
        )

    def world_to_screen(
        self, point: np.ndarray, spin: float, width: int, height: int
    ) -> tuple[float, float] | None:
        """Project a world-space point to pixel coordinates.

        Returns ``None`` when the point falls behind the camera or too close to
        the image plane.  The projection is the same pinhole used by the shader.
        """
        origin = self.world_position(spin)
        east, north, radial = self.local_basis()
        rel = np.asarray(point, dtype=float) - origin
        depth = float(rel @ (-radial))
        if depth <= 1e-4:
            return None
        x = float(rel @ east)
        y = float(rel @ north)
        tan_half = math.tan(0.5 * math.radians(self.fov))
        u = (x / depth) / (tan_half * max(self.aspect, 1e-6))
        v = (y / depth) / tan_half
        return ((u * 0.5 + 0.5) * width, (0.5 - v * 0.5) * height)

    def ray_frame(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """World-space (forward, right, up) basis for the pinhole camera."""
        yaw = math.radians(self.yaw)
        pitch = math.radians(self.pitch)
        fwd = np.array([-1.0, -math.tan(pitch), math.tan(yaw)])
        fwd /= np.linalg.norm(fwd)
        right = np.array([fwd[2], 0.0, -fwd[0]])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        east, north, radial = self.local_basis()

        def to_world(v: np.ndarray) -> np.ndarray:
            return v[0] * radial + (-v[1]) * north + v[2] * east

        return to_world(fwd), to_world(right), to_world(up)

    def local_basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Unit Cartesian (east, north, radial) directions at the camera."""
        _, th, ph = self.bl()
        st, ct = math.sin(th), math.cos(th)
        cp, sp = math.cos(ph), math.sin(ph)
        e_r = np.array([st * cp, st * sp, ct])
        e_th = np.array([ct * cp, ct * sp, -st])
        e_ph = np.array([-sp, cp, 0.0])
        return e_ph, -e_th, e_r

    def local_ray(self, u: float, v: float) -> np.ndarray:
        """Ray direction in the local (radial, θ, φ) frame for u,v ∈ [-1, 1]."""
        yaw = math.radians(self.yaw)
        pitch = math.radians(self.pitch)
        fwd = np.array([-1.0, -math.tan(pitch), math.tan(yaw)])
        fwd /= np.linalg.norm(fwd)
        right = np.array([fwd[2], 0.0, -fwd[0]])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        tan_half = math.tan(0.5 * math.radians(self.fov))
        d = fwd + tan_half * (self.aspect * u * right + v * up)
        return d / np.linalg.norm(d)

    def world_ray(self, u: float, v: float) -> np.ndarray:
        east, north, _ = self.local_basis()
        d = self.local_ray(u, v)
        # local components are (radial, theta, phi); north = -theta
        return d[0] * np.cross(east, north) + (-d[1]) * north + d[2] * east

    def project_local(self, ax: float, ay: float) -> tuple[float, float]:
        """Project a small local sky offset (radians, east/north) to u,v."""
        yaw = math.radians(self.yaw)
        pitch = math.radians(self.pitch)
        fwd = np.array([-1.0, -math.tan(pitch), math.tan(yaw)])
        fwd /= np.linalg.norm(fwd)
        right = np.array([fwd[2], 0.0, -fwd[0]])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        d = fwd + ax * right + ay * up
        tan_half = math.tan(0.5 * math.radians(self.fov))
        u = (d @ right) / max(d @ fwd, 1e-6) / (tan_half * self.aspect)
        v = (d @ up) / max(d @ fwd, 1e-6) / tan_half
        return float(u), float(v)

    def screen_point(self, ax: float, ay: float, width: int, height: int) -> tuple[float, float]:
        u, v = self.project_local(ax, ay)
        return ((u * 0.5 + 0.5) * width, (0.5 - v * 0.5) * height)

    def pixel_ray(self, x: float, y: float, width: int, height: int) -> tuple[float, float]:
        u = x / max(width - 1, 1) * 2.0 - 1.0
        v = 1.0 - y / max(height - 1, 1) * 2.0
        return u, v

    def static_lapse(self, spin: float) -> float:
        r, th, _ = self.bl()
        sigma = r * r + spin * spin * math.cos(th) ** 2
        g_tt = -(1.0 - 2.0 * r / sigma)
        return math.sqrt(max(-g_tt, 1e-9))

    def shadow_curve_local(
        self,
        spin: float,
        *,
        samples: int = 360,
        prograde_sign: float = 1.0,
    ) -> list[tuple[float, float]]:
        """Apparent shadow boundary as local sky angles (radians).

        The Bardeen critical curve is computed in asymptotic image coordinates
        and converted to a static observer's local angles with the exact
        Schwarzschild relation ``sin α = b √(1−r_s/r)/r``.  For Kerr this is a
        close approximation (the exact conversion also rotates the local frame
        by the frame-dragging term); the rendered shadow is always the ground
        truth.
        """
        r, th, _ = self.bl()
        curve = kerr.bardeen_shadow_curve(spin, th, 1.0, samples)
        lapse = self.static_lapse(spin)
        pts: list[tuple[float, float]] = []
        for alpha, beta in zip(curve.alpha, curve.beta):
            b = math.hypot(alpha, beta)
            if b < 1e-9:
                continue
            s = min(1.0, b * lapse / max(r, 1e-6))
            ang = math.asin(s)
            ex = prograde_sign * alpha / b
            ey = beta / b
            pts.append((ang * ex, ang * ey))
        return pts

    def photon_ring_local(self, spin: float, samples: int = 180) -> list[tuple[float, float]]:
        r, th, _ = self.bl()
        b_min, b_max = lensing.photon_ring_impact_parameters(spin, 1.0)
        # Draw both equatorial photon-ring impact parameters as full circles:
        # in an edge-on view they are the two vertical edges of the shadow.
        lapse = self.static_lapse(spin)
        out: list[tuple[float, float]] = []
        for b in (b_min, b_max):
            s = min(1.0, b * lapse / max(r, 1e-6))
            ang = math.asin(s)
            for i in range(samples + 1):
                t = 2.0 * math.pi * i / samples
                out.append((ang * math.cos(t), ang * math.sin(t)))
            out.append((float("nan"), float("nan")))
        return out

    def angular_scale_microarcsec_per_pixel(
        self, mass_msun: float, distance_kpc: float, height: int
    ) -> float:
        from ..physics import constants as c
        from ..physics import units

        if distance_kpc <= 0:
            return 0.0
        pixel_angle = math.radians(self.fov) / max(height, 1)
        return pixel_angle * distance_kpc * c.KPC / c.MICROARCSEC


def camera_from_config(config) -> OrbitCamera:
    cam = config.camera
    return OrbitCamera(
        distance=cam.distance,
        inclination=cam.inclination,
        azimuth=cam.azimuth,
        fov=cam.fov,
        yaw=cam.yaw,
        pitch=cam.pitch,
        aspect=getattr(cam, "aspect", 16.0 / 9.0),
    )
