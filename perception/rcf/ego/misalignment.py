"""Online radar yaw-misalignment estimation (radar "auto-alignment").

If the radar is mounted rotated by theta (yaw) but the software assumes the nominal mounting, every
detection is reported rotated by -theta. The Doppler-fitted sensor velocity rotates with it:
    v_s,measured = R(-theta) v_s,expected
where v_s,expected is what the sensor velocity should be according to the vehicle (CAN wheel speed +
yaw rate + lever arm, rear axle has ~no lateral velocity). So per scan:
    theta_k = angle(v_s,expected) - angle(v_s,measured)
The estimator combines scans robustly (weighted median, weight ~ speed^2 because the angle noise
scales with 1/speed) and only uses scans with enough speed and moderate yaw rate.
"""
from __future__ import annotations

import numpy as np


def rot2(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def inject_misalignment(x, y, vx, vy, theta: float):
    """What a radar physically rotated by +theta (to the left) would report: everything rotated by -theta."""
    R = rot2(-theta)
    xy = np.column_stack([x, y]) @ R.T
    v = np.column_stack([vx, vy]) @ R.T
    return xy[:, 0], xy[:, 1], v[:, 0], v[:, 1]


def expected_sensor_velocity(v_ego_x: float, yaw_rate: float, mount_xy: np.ndarray, R_ego_radar: np.ndarray):
    """Sensor velocity in the radar frame predicted from vehicle signals (no lateral velocity at rear axle)."""
    v_sensor_ego = np.array([v_ego_x - yaw_rate * mount_xy[1], yaw_rate * mount_xy[0]])
    return R_ego_radar.T @ v_sensor_ego


def scan_angle(v_expected: np.ndarray, v_measured: np.ndarray) -> float:
    """Per-scan misalignment estimate (rad), wrapped to [-pi, pi)."""
    d = np.arctan2(v_expected[1], v_expected[0]) - np.arctan2(v_measured[1], v_measured[0])
    return float((d + np.pi) % (2 * np.pi) - np.pi)


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    v, w = values[order], weights[order]
    c = np.cumsum(w)
    return float(v[np.searchsorted(c, 0.5 * c[-1])])


class MisalignmentEstimator:
    def __init__(self, min_speed_mps: float = 3.0, max_yaw_rate: float = np.radians(10.0),
                 max_abs_angle: float = np.radians(10.0)):
        self.min_speed = min_speed_mps
        self.max_yaw = max_yaw_rate
        self.max_angle = max_abs_angle
        self.angles: list = []
        self.weights: list = []

    def update(self, angle: float, speed: float, yaw_rate: float) -> bool:
        """Add one scan; returns True if it was used."""
        if not np.isfinite(angle) or speed < self.min_speed or abs(yaw_rate) > self.max_yaw \
                or abs(angle) > self.max_angle:
            return False
        self.angles.append(angle)
        self.weights.append(speed ** 2)
        return True

    @property
    def count(self) -> int:
        return len(self.angles)

    def estimate(self) -> float:
        if not self.angles:
            return float("nan")
        return weighted_median(np.array(self.angles), np.array(self.weights))
