"""Synthetic tests for the slip / slip-slope grip indicators."""
import numpy as np
import pytest

from rcf.ego.grip import fit_slip_slope, radius_ratio, slip


def _drive(C, k=1.004, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    v_rear = rng.uniform(6, 15, n)
    torque = rng.uniform(-80, 150, n)
    torque[: n // 10] = rng.normal(0, 3, n // 10)                  # coasting segment
    s = torque / C / 100.0 + rng.normal(0, 0.0005, n)               # slip fraction
    v_front = k * v_rear * (1 + s)
    return v_front, v_rear, torque


def test_radius_ratio_from_coasting():
    vf, vr, tq = _drive(C=60.0, k=1.004)
    assert radius_ratio(vf, vr, tq, np.ones(len(vr), bool)) == pytest.approx(1.004, abs=2e-4)


def test_slip_slope_recovered_and_lower_on_low_grip():
    for C in (80.0, 40.0):
        vf, vr, tq = _drive(C=C)
        k = radius_ratio(vf, vr, tq, np.ones(len(vr), bool))
        fit = fit_slip_slope(slip(vf, vr, k), tq, np.ones(len(vr), bool))
        assert fit.slope_nm_per_pct == pytest.approx(C, rel=0.05) and fit.r2 > 0.8


def test_not_enough_excitation_returns_none():
    vf, vr, tq = _drive(C=60.0)
    tq = tq * 0.05                                                  # gentle driving only
    assert fit_slip_slope(slip(vf, vr, 1.004), tq, np.ones(len(vr), bool)) is None
