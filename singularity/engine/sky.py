"""Procedural star catalogue baked into an equirectangular HDR texture.

Sampling a texture instead of evaluating a grid in the shader avoids the
cube-map seams and the lattice patterns that a per-cell star grid produces on
the sphere.  The catalogue is generated once, in linear light, and sampled with
bilinear filtering; lensing then stretches the same physical stars.
"""

from __future__ import annotations

import numpy as np

from ..physics.disk import blackbody_linear_rgb


def _splat(
    image: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    amplitude: np.ndarray,
    colour: np.ndarray,
    sigma: np.ndarray,
) -> None:
    """Add Gaussian point-spreads, wrapping in longitude and clamping at poles."""
    height, width, _ = image.shape
    radius = 2
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    ox, oy = np.meshgrid(offsets, offsets)
    xs = (x[:, None, None] + ox[None, :, :]).round().astype(np.int64) % width
    ys = np.clip(
        (y[:, None, None] + oy[None, :, :]).round().astype(np.int64), 0, height - 1
    )
    s = np.maximum(sigma, 0.55)[:, None, None]
    patch = np.exp(-(ox[None, :, :] ** 2 + oy[None, :, :] ** 2) / (2.0 * s * s))
    weight = patch * amplitude[:, None, None]
    flat_y = ys.ravel()
    flat_x = xs.ravel()
    for channel in range(3):
        values = (weight * colour[:, None, None, channel]).ravel()
        np.add.at(image[:, :, channel], (flat_y, flat_x), values)


def generate_star_texture(
    width: int = 4096,
    height: int = 2048,
    *,
    seed: int = 20240517,
) -> np.ndarray:
    """Return an ``(H, W, 3)`` float32 linear-light star field."""
    rng = np.random.default_rng(seed)
    image = np.zeros((height, width, 3), dtype=np.float32)

    # A dense faint population plus a sparse bright one.  Uniform on the
    # sphere, then projected to equirectangular pixels.
    for count, mag_lo, mag_hi, sigma_lo, sigma_hi in (
        (26000, 0.020, 0.110, 0.50, 0.72),
        (3200, 0.18, 0.95, 0.62, 0.88),
        (90, 2.0, 9.0, 0.80, 1.15),
    ):
        z = rng.uniform(-1.0, 1.0, count)
        phi = rng.uniform(-np.pi, np.pi, count)
        x = (phi / (2.0 * np.pi) + 0.5) * width
        y = np.arccos(np.clip(z, -1.0, 1.0)) / np.pi * height
        amplitude = rng.uniform(mag_lo, mag_hi, count)
        amplitude *= rng.lognormal(0.0, 0.35, count)
        temperature = rng.uniform(2600.0, 15000.0, count)
        colours = np.array([blackbody_linear_rgb(float(t)) for t in temperature])
        sigma = rng.uniform(sigma_lo, sigma_hi, count)
        _splat(image, x, y, amplitude, colours, sigma)

    # A faint unresolved background keeps the sky from looking empty.
    count = 40000
    z = rng.uniform(-1.0, 1.0, count)
    phi = rng.uniform(-np.pi, np.pi, count)
    x = (phi / (2.0 * np.pi) + 0.5) * width
    y = np.arccos(np.clip(z, -1.0, 1.0)) / np.pi * height
    _splat(
        image,
        x,
        y,
        rng.uniform(0.003, 0.012, count),
        np.array([[0.72, 0.80, 1.0]] * count),
        np.full(count, 0.55),
    )

    return image
