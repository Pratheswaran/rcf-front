"""Radar-only ego-velocity from Doppler, lever-arm handling and Doppler compensation.

Physics (2D, radar frame, x forward, y left):
  A stationary target in unit direction u is seen with radial velocity  v_r = -u . v_s
  (negative = approaching), where v_s is the velocity of the RADAR SENSOR. With many stationary
  returns, v_s follows from least squares; RANSAC rejects moving objects and clutter.

Lever arm: the sensor sits at r_m (e.g. front bumper, ~3.4 m ahead of the ego origin on the rear
axle). In a turn with yaw rate w it moves faster sideways than the car's origin:
  v_s = v_ego + w x r_m   ->   v_ego = (v_s,x + w * r_m,y ,  v_s,y - w * r_m,x)
Compensation: v_r,comp = v_r + u . v_s   (stationary targets -> 0, moving targets keep their own motion)
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def radial_geometry(x: np.ndarray, y: np.ndarray, vx: np.ndarray, vy: np.ndarray):
    """Unit line-of-sight vectors (N, 2) and radial velocities (N,) from point positions and velocity vectors.

    Works whether the sensor reports a full velocity vector or a radial velocity split into x/y:
    the projection onto the line of sight keeps only the Doppler (radial) part.
    """
    rng = np.hypot(x, y)
    rng = np.where(rng > 1e-6, rng, 1e-6)
    u = np.column_stack([x / rng, y / rng])
    vr = u[:, 0] * vx + u[:, 1] * vy
    return u, vr


def fit_sensor_velocity(u: np.ndarray, vr: np.ndarray) -> np.ndarray:
    """Least-squares sensor velocity from  vr = -u . v_s."""
    v_s, *_ = np.linalg.lstsq(-u, vr, rcond=None)
    return v_s


def ransac_sensor_velocity(u: np.ndarray, vr: np.ndarray, threshold: float = 0.25, iterations: int = 60,
                           min_inliers: int = 6, min_inlier_ratio: float = 0.3,
                           rng: Optional[np.random.Generator] = None, pairs=None,
                           sample_log: Optional[list] = None) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """Robust sensor velocity; returns (v_s or None, inlier mask).

    Fails (None) when there are too few stationary-looking returns, e.g. in a traffic jam where most
    returns are moving vehicles: the caller must then fall back to wheel odometry.

    For golden-output tests: `sample_log` (a list) receives every sampled index pair, and `pairs`
    replays a given sequence of pairs instead of drawing random ones, so another implementation (the C++
    port) can reproduce the result exactly.
    """
    n = len(vr)
    mask = np.zeros(n, dtype=bool)
    if n < max(2, min_inliers):
        return None, mask
    rng = rng or np.random.default_rng(0)
    best = mask
    for it in range(len(pairs) if pairs is not None else iterations):
        idx = np.asarray(pairs[it]) if pairs is not None else rng.choice(n, 2, replace=False)
        if sample_log is not None:
            sample_log.append((int(idx[0]), int(idx[1])))
        A = -u[idx]
        if abs(np.linalg.det(A)) < 0.05:  # nearly the same direction: ill-conditioned pair
            continue
        v = np.linalg.solve(A, vr[idx])
        inl = np.abs(vr + u @ v) < threshold
        if inl.sum() > best.sum():
            best = inl
    if best.sum() < min_inliers or best.mean() < min_inlier_ratio:
        return None, best
    v_s = fit_sensor_velocity(u[best], vr[best])
    best = np.abs(vr + u @ v_s) < threshold  # final inliers from the refined fit
    return fit_sensor_velocity(u[best], vr[best]), best


def sensor_to_ego_velocity(v_s_ego_axes: np.ndarray, mount_xy: np.ndarray, yaw_rate: float) -> np.ndarray:
    """Remove the lever-arm effect: sensor velocity (already in ego axes) -> velocity of the ego origin."""
    return np.array([v_s_ego_axes[0] + yaw_rate * mount_xy[1], v_s_ego_axes[1] - yaw_rate * mount_xy[0]])


def compensate_radial(u: np.ndarray, vr: np.ndarray, v_s: np.ndarray) -> np.ndarray:
    """Ego-motion-compensated radial velocity (stationary targets -> ~0)."""
    return vr + u @ v_s
