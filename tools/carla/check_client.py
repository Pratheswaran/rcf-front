#!/usr/bin/env python3
"""Check the dev image: CARLA client importable and numpy unchanged (nuscenes-devkit needs numpy 1.x)."""
import carla
import numpy
import nuscenes  # noqa: F401  (import must still work)

print("carla OK", carla.__file__)
print("numpy", numpy.__version__)
