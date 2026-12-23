"""Synthetic tests for radar Doppler ego-velocity, lever arm and compensation."""
import numpy as np
import pytest

from rcf.ego.radar_ego import (
    compensate_radial, radial_geometry, ransac_sensor_velocity, sensor_to_ego_velocity,
)


def _scene(v_s=(10.0, 0.8), n_static=40, n_moving=10, seed=0):
    rng = np.random.default_rng(seed)
    az = rng.uniform(-0.8, 0.8, n_static + n_moving)
    r = rng.uniform(5, 60, az.size)
    x, y = r * np.cos(az), r * np.sin(az)
    u = np.column_stack([np.cos(az), np.sin(az)])
    v_obj = np.zeros((az.size, 2))
    v_obj[n_static:] = rng.uniform(-8, 8, (n_moving, 2))           # moving vehicles
    vr = np.sum(u * (v_obj - np.array(v_s)), axis=1) + rng.normal(0, 0.05, az.size)
    return x, y, u, vr, n_static


def test_radial_geometry_projects_velocity_on_line_of_sight():
    u, vr = radial_geometry(np.array([3.0]), np.array([4.0]), np.array([1.0]), np.array([0.0]))
    assert u[0] == pytest.approx([0.6, 0.8]) and vr[0] == pytest.approx(0.6)


def test_ransac_recovers_sensor_velocity_despite_moving_targets():
    x, y, u, vr, n_static = _scene()
    v_s, inl = ransac_sensor_velocity(u, vr)
    assert v_s == pytest.approx([10.0, 0.8], abs=0.05)
    assert inl[:n_static].mean() > 0.9


def test_ransac_fails_safely_when_almost_everything_moves():
    x, y, u, vr, _ = _scene(n_static=2, n_moving=30)
    v_s, _ = ransac_sensor_velocity(u, vr)
    assert v_s is None


def test_lever_arm_turn():
    # Car origin (rear axle) drives straight at 8 m/s, turning at 0.5 rad/s; radar 3.4 m ahead.
    # The radar itself moves sideways at w * 3.4 = 1.7 m/s; removing the lever arm restores v_y = 0.
    v_sensor = np.array([8.0, 0.5 * 3.4])
    assert sensor_to_ego_velocity(v_sensor, np.array([3.4, 0.0]), 0.5) == pytest.approx([8.0, 0.0])


def test_compensation_zeroes_static_targets():
    x, y, u, vr, n_static = _scene(n_moving=0)
    comp = compensate_radial(u, vr, np.array([10.0, 0.8]))
    assert np.sqrt(np.mean(comp ** 2)) < 0.1
