"""Physics of black holes, null geodesics and thin accretion disks.

Everything here uses geometric units ``G = c = 1`` unless explicitly stated.
The black-hole mass is the unit of length, so a radius ``r = 6`` means
``r = 6 GM/c²``.  :mod:`singularity.physics.units` converts to SI.
"""

from . import constants, disk, geodesics, kerr, lensing, redshift, schwarzschild, units

__all__ = [
    "constants",
    "disk",
    "geodesics",
    "kerr",
    "lensing",
    "redshift",
    "schwarzschild",
    "units",
]
