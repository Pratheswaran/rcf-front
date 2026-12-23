"""Synthetic tests for multi-sweep radar accumulation (no dataset needed)."""
import numpy as np
import pytest

from rcf.data.nuscenes_front import RADAR_FIELDS
from rcf.data.radar_accum import RadarSweep, accumulate


def _pose(x: float) -> np.ndarray:
    T = np.eye(4)
    T[0, 3] = x
    return T


def _sweep(x_point: float, ego_x: float, t_us: int, vx: float = 0.0) -> RadarSweep:
    pts = np.zeros((1, len(RADAR_FIELDS)))
    pts[0, 0] = x_point
    pts[0, RADAR_FIELDS.index("vx_comp")] = vx
    return RadarSweep(pts, t_us, np.eye(4), _pose(ego_x))


def test_static_target_lands_on_same_spot_with_ego_compensation():
    # Wall at world x=20. Ego drives 10 m/s; old scan 0.1 s earlier saw it at 21 m, new scan at 20 m.
    sweeps = [_sweep(20.0, ego_x=0.0, t_us=1_000_000), _sweep(21.0, ego_x=-1.0, t_us=900_000)]
    xyz, age = accumulate(sweeps, _pose(0.0), cam_timestamp_us=1_000_000, mode="ego")
    np.testing.assert_allclose(xyz[:, 0], [20.0, 20.0])
    np.testing.assert_allclose(age, [0.0, 0.1])


def test_naive_stacking_smears_static_target():
    sweeps = [_sweep(20.0, ego_x=0.0, t_us=1_000_000), _sweep(21.0, ego_x=-1.0, t_us=900_000)]
    xyz, _ = accumulate(sweeps, _pose(0.0), cam_timestamp_us=1_000_000, mode="none")
    np.testing.assert_allclose(xyz[:, 0], [20.0, 21.0])  # 1 m smear


def test_moving_target_needs_velocity_propagation():
    # Ego parked. Car ahead moves away at 5 m/s: 30.0 m at t=0.8 s, 30.5 m at t=0.9 s; camera at 0.9 s.
    sweeps = [_sweep(30.5, 0.0, 900_000, vx=5.0), _sweep(30.0, 0.0, 800_000, vx=5.0)]
    ego_only, _ = accumulate(sweeps, _pose(0.0), 900_000, mode="ego")
    with_vel, _ = accumulate(sweeps, _pose(0.0), 900_000, mode="ego+velocity")
    np.testing.assert_allclose(ego_only[:, 0], [30.5, 30.0])
    np.testing.assert_allclose(with_vel[:, 0], [30.5, 30.5])


def test_unknown_mode_rejected():
    with pytest.raises(ValueError):
        accumulate([], np.eye(4), 0, mode="magic")
