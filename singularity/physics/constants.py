"""Physical and astronomical constants (SI unless noted)."""

from __future__ import annotations

import math

# Fundamental constants (CODATA 2018 / IAU 2015 nominal values)
G = 6.67430e-11  # m^3 kg^-1 s^-2
C = 299_792_458.0  # m s^-1
HBAR = 1.054_571_817e-34  # J s
K_B = 1.380_649e-23  # J K^-1
SIGMA_SB = 5.670_374_419e-8  # W m^-2 K^-4

# Astronomy
M_SUN = 1.988_47e30  # kg
R_SUN = 6.957e8  # m
AU = 1.495_978_707e11  # m
PARSEC = 3.085_677_581e16  # m
KPC = 1.0e3 * PARSEC
MPC = 1.0e6 * PARSEC
LIGHT_YEAR = 9.460_730_472e15  # m
YEAR = 31_557_600.0  # s (Julian year)
DAY = 86_400.0

# Geometry of a solar mass in geometric units
# M_geo = G M / c^2  [m],  T_geo = G M / c^3  [s]
M_GEOM_SUN = G * M_SUN / (C * C)  # ~1476.625 m
T_GEOM_SUN = G * M_SUN / (C * C * C)  # ~4.9255e-6 s

# Convenient conversions
KM = 1.0e3
MICROARCSEC = math.pi / (180.0 * 3600.0 * 1.0e6)  # radians

# Defaults used by the renderer / UI (geometric units, M = 1)
DEFAULT_CAMERA_DISTANCE = 26.0
DEFAULT_DISK_OUTER_RADIUS = 18.0
DEFAULT_FOV_DEG = 50.0
