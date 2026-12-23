"""Synthetic tests for CAN signal helpers (no dataset needed)."""
import numpy as np
import pytest

from rcf.ego.can_signals import best_time_offset, calibrate_wheel_radius, interp, rpm_to_mps


def test_rpm_conversion():
    # 0.31 m radius: one turn = 1.948 m; 60 rpm = 1 turn/s
    assert rpm_to_mps(60.0, 0.31) == pytest.approx(2 * np.pi * 0.31)


def test_radius_calibration_recovers_true_radius():
    rng = np.random.default_rng(0)
    v = np.linspace(0, 15, 500)
    rpm = v * 60 / (2 * np.pi * 0.305) + rng.normal(0, 0.5, v.size)
    assert calibrate_wheel_radius(rpm, v) == pytest.approx(0.305, abs=0.001)


def test_calibration_needs_moving_samples():
    with pytest.raises(ValueError):
        calibrate_wheel_radius(np.zeros(100), np.zeros(100))


def test_interp_vector_signal_and_nan_outside():
    out = interp(np.array([0.5, 2.0]), np.array([0.0, 1.0]), np.array([[0, 10], [2, 20]]))
    assert out[0].tolist() == [1.0, 15.0] and np.isnan(out[1]).all()


def test_time_offset_found():
    t = np.arange(0, 10, 0.01)
    v_ref = 5 + np.sin(t)
    v_late = 5 + np.sin(t - 0.04)   # signal arrives 40 ms late
    d, err = best_time_offset(t[50:-50], v_ref[50:-50], t, v_late)
    assert d == pytest.approx(0.04, abs=0.003) and err < 0.01
