"""Synthetic tests for radar yaw-misalignment estimation."""
import numpy as np
import pytest

from rcf.ego.misalignment import (
    MisalignmentEstimator, expected_sensor_velocity, inject_misalignment, scan_angle, weighted_median,
)
from rcf.ego.radar_ego import radial_geometry, ransac_sensor_velocity


def _scan(v_s, rng, n=45):
    az = rng.uniform(-0.8, 0.8, n)
    r = rng.uniform(5, 60, n)
    u = np.column_stack([np.cos(az), np.sin(az)])
    vr = -(u @ v_s) + rng.normal(0, 0.05, n)
    return r * u[:, 0], r * u[:, 1], vr * u[:, 0], vr * u[:, 1]


@pytest.mark.parametrize("theta_deg", [-3.0, 0.5, 2.0])
def test_injected_misalignment_is_recovered(theta_deg):
    rng = np.random.default_rng(3)
    mount = np.array([3.4, 0.0])
    est = MisalignmentEstimator()
    for k in range(200):
        v, w = 8 + np.sin(k / 20), 0.02 * np.sin(k / 15)
        v_exp = expected_sensor_velocity(v, w, mount, np.eye(2))
        x, y, vx, vy = inject_misalignment(*_scan(v_exp, rng), np.radians(theta_deg))
        u, vr = radial_geometry(x, y, vx, vy)
        v_meas, _ = ransac_sensor_velocity(u, vr, rng=rng)
        est.update(scan_angle(v_exp, v_meas), v, w)
    assert np.degrees(est.estimate()) == pytest.approx(theta_deg, abs=0.1)


def test_gating_rejects_slow_and_turning_scans():
    est = MisalignmentEstimator()
    assert not est.update(0.01, speed=1.0, yaw_rate=0.0)
    assert not est.update(0.01, speed=8.0, yaw_rate=0.5)
    assert est.update(0.01, speed=8.0, yaw_rate=0.0) and est.count == 1


def test_weighted_median_ignores_outlier():
    assert weighted_median(np.array([0.0, 0.01, 0.02, 5.0]), np.ones(4)) == pytest.approx(0.01)
