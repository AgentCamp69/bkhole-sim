#!/usr/bin/env python3
"""SINGULARITY launcher.

Run with::

    python main.py

The full application lives in the :mod:`singularity` package.
"""

from singularity.app import main

if __name__ == "__main__":
    raise SystemExit(main())
