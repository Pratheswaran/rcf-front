"""Kinematic bicycle model helpers and steering calibration.

The car is modelled as a bicycle: one steered front wheel, one rear wheel, wheelbase L.
At low lateral acceleration the yaw rate is
    yaw_rate = v * tan(delta_f) / L  ~=  v * delta_f / L,   delta_f = (steering_wheel_angle - offset) / ratio
Only the product L * ratio matters for yaw rate, so a wrong wheelbase is absorbed by the fitted ratio.
"""
from __future__ import annotations

import numpy as np

ZOE_WHEELBASE_M = 2.588  # Renault Zoe (manufacturer data); only L * ratio is identifiable from data


def bicycle_yaw_rate(v: np.ndarray, steer_wheel_rad: np.ndarray, ratio: float, offset_rad: float = 0.0,
                     wheelbase_m: float = ZOE_WHEELBASE_M) -> np.ndarray:
    """Yaw rate (rad/s) predicted by the kinematic bicycle model."""
    delta_f = (np.asarray(steer_wheel_rad) - offset_rad) / ratio
    return np.asarray(v) * np.tan(delta_f) / wheelbase_m


def calibrate_steering(v, steer_wheel_rad, yaw_rate_ref, wheelbase_m: float = ZOE_WHEELBASE_M,
                       min_speed_mps: float = 2.0, max_lat_acc: float = 3.0):
    """Fit steering ratio and steering-wheel offset by linear least squares.

    yaw_rate * L = (1/ratio) * v * steer - (offset/ratio) * v      (small-angle bicycle model)
    Uses moving samples with moderate lateral acceleration (|v * yaw_rate| < max_lat_acc),
    where tyre slip is small and the kinematic model holds.
    Returns (ratio, offset_rad).
    """
    v, s, r = map(np.asarray, (v, steer_wheel_rad, yaw_rate_ref))
    ok = np.isfinite(v) & np.isfinite(s) & np.isfinite(r) & (v > min_speed_mps) & (np.abs(v * r) < max_lat_acc)
    if ok.sum() < 20:
        raise ValueError("not enough moving samples to calibrate steering")
    A = np.column_stack([v[ok] * s[ok], v[ok]])
    (a, b), *_ = np.linalg.lstsq(A, r[ok] * wheelbase_m, rcond=None)
    ratio = 1.0 / a
    return float(ratio), float(-b * ratio)
