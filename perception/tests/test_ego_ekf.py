"""Synthetic tests for the bicycle model, steering calibration and the speed/yaw EKF."""
import numpy as np
import pytest

from rcf.ego.ekf import EkfNoise, SpeedYawEKF, run_ekf
from rcf.ego.vehicle_model import ZOE_WHEELBASE_M, bicycle_yaw_rate, calibrate_steering


def test_bicycle_model_circle():
    # 10 m/s, front wheel at 0.1 rad: yaw rate = v * tan(0.1) / L
    r = bicycle_yaw_rate(10.0, 1.6, ratio=16.0)
    assert r == pytest.approx(10 * np.tan(0.1) / ZOE_WHEELBASE_M)


def test_steering_calibration_recovers_ratio_and_offset():
    rng = np.random.default_rng(1)
    v = rng.uniform(2, 12, 2000)
    s = rng.uniform(-1.0, 1.0, 2000)
    r = bicycle_yaw_rate(v, s, ratio=15.5, offset_rad=0.03) + rng.normal(0, 0.003, 2000)
    ratio, off = calibrate_steering(v, s, r, max_lat_acc=100)
    assert ratio == pytest.approx(15.5, rel=0.02) and off == pytest.approx(0.03, abs=0.005)


def _events(T=20.0, bias=0.02, with_imu=True, with_bike=True, seed=0):
    rng = np.random.default_rng(seed)
    ev, truth = [], []
    for t in np.arange(0, T, 0.01):
        v = 8 + np.sin(0.2 * t)
        r = 0.2 * np.sin(0.5 * t)
        truth.append((t, v, r))
        ev.append((t, "wheel", v + rng.normal(0, 0.05)))
        if with_imu:
            ev.append((t + 0.001, "imu", r + bias + rng.normal(0, 0.01)))
        if with_bike:
            ev.append((t + 0.002, "bicycle", r / v))  # kappa
    return ev, np.array(truth)


def test_ekf_tracks_speed_and_learns_gyro_bias():
    ev, truth = _events()
    t, x, std = run_ekf(ev)
    v_true = np.interp(t, truth[:, 0], truth[:, 1])
    r_true = np.interp(t, truth[:, 0], truth[:, 2])
    late = t > 10
    assert np.sqrt(np.mean((x[late, 0] - v_true[late]) ** 2)) < 0.03   # better than one wheel reading (0.05)
    assert np.sqrt(np.mean((x[late, 1] - r_true[late]) ** 2)) < 0.01
    assert x[-1, 3] == pytest.approx(0.02, abs=0.005)                   # bias learned via the bicycle constraint


def test_ekf_survives_imu_loss():
    ev, truth = _events(with_imu=False)
    t, x, _ = run_ekf(ev, use=("wheel", "bicycle"))
    r_true = np.interp(t, truth[:, 0], truth[:, 2])
    assert np.sqrt(np.mean((x[t > 5, 1] - r_true[t > 5]) ** 2)) < 0.02


def test_gate_rejects_outlier():
    ekf = SpeedYawEKF(EkfNoise(), v0=10.0)
    ekf.P[:] = np.diag([0.01, 0.01, 0.01, 1e-6])
    assert ekf.update_wheel(30.0) is False and ekf.x[0] == 10.0


def test_start_at_speed_when_imu_arrives_first():
    # Regression: an IMU message before the first wheel speed used to leave v = 0 while the car drove at
    # 12 m/s; the outlier gate then rejected every wheel reading for seconds.
    ev = [(0.0, "imu", 0.0)] + [(0.01 * k + 0.005, "wheel", 12.0) for k in range(300)]
    t, x, _ = run_ekf(ev, use=("wheel", "imu"))
    assert t[0] > 0 and abs(x[0, 0] - 12.0) < 1e-9
    assert np.max(np.abs(x[:, 0] - 12.0)) < 0.05
