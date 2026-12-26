"""Passive tyre-road grip indicators from CAN signals (feasibility stage).

Longitudinal slip of the driven (front) wheels relative to the free-rolling (rear) wheels of a
front-wheel-drive car:
    s = (v_front / k - v_rear) / v_rear,     k = front/rear rolling-radius ratio measured while coasting
Under traction or regenerative braking the driven tyres need a little slip to transmit force; in the
low-slip range the relation is roughly linear, slip = torque / C, and the "slip slope" C (here in
N m of motor torque per % slip) is a classic indicator of road grip: lower on wet or slippery roads.
Only straight, steady driving is used, because in turns the front and rear wheels travel different
paths and that geometry difference would look like slip.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def moving_average(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return x
    k = np.ones(n) / n
    return np.convolve(x, k, mode="same")


def slip(v_front: np.ndarray, v_rear: np.ndarray, k: float) -> np.ndarray:
    v_rear = np.where(np.abs(v_rear) > 1e-3, v_rear, np.nan)
    return (v_front / k - v_rear) / v_rear


def radius_ratio(v_front, v_rear, torque, mask, max_abs_torque: float = 15.0) -> float:
    """Front/rear speed ratio while coasting (near-zero torque): removes tyre-size differences."""
    m = mask & (np.abs(torque) < max_abs_torque) & (v_rear > 3.0)
    if m.sum() < 50:
        return float("nan")
    return float(np.median(v_front[m] / v_rear[m]))


@dataclass
class SlipSlope:
    slope_nm_per_pct: float   # torque per % slip (higher = stiffer tyre/road contact = more grip)
    intercept_pct: float
    r2: float
    n: int
    torque_span: float


def fit_slip_slope(slip_frac: np.ndarray, torque: np.ndarray, mask: np.ndarray, min_n: int = 200,
                   min_span: float = 40.0) -> SlipSlope | None:
    """Least-squares fit slip% = torque / C + b on the selected samples; None if not enough excitation."""
    m = mask & np.isfinite(slip_frac) & np.isfinite(torque)
    if m.sum() < min_n:
        return None
    s, t = slip_frac[m] * 100.0, torque[m]
    span = float(np.percentile(t, 95) - np.percentile(t, 5))
    if span < min_span:
        return None
    A = np.column_stack([t, np.ones_like(t)])
    (a, b), *_ = np.linalg.lstsq(A, s, rcond=None)
    pred = A @ np.array([a, b])
    ss_res, ss_tot = np.sum((s - pred) ** 2), np.sum((s - s.mean()) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    slope = float(1.0 / a) if abs(a) > 1e-9 else float("inf")
    return SlipSlope(slope, float(b), r2, int(m.sum()), span)
