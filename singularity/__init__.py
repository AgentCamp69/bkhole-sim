"""SINGULARITY — a general-relativistic black hole visualizer.

The package is split into four layers:

* :mod:`singularity.physics` — metrics, geodesics, disk and redshift models.
* :mod:`singularity.engine` — GPU ray tracer, camera and post-processing.
* :mod:`singularity.ui` — Qt desktop interface.
* :mod:`singularity.config` / :mod:`singularity.presets` — state and presets.

All physics is expressed in geometric units ``G = c = 1`` with the black-hole
mass used as the length unit unless a function documents otherwise.
"""

__version__ = "1.0.0"
__app_name__ = "SINGULARITY"
