import numpy as np

from rcf.uncertainty import (ConformalTable, conformal_quantile, expected_calibration_error, isotonic_knots,
                             range_bin)


def test_conformal_quantile_gives_marginal_coverage():
    rng = np.random.default_rng(0)
    covered = []
    for _ in range(300):
        cal, new = rng.exponential(1.0, 200), rng.exponential(1.0)
        covered.append(new <= conformal_quantile(cal, 0.1))
    assert 0.86 <= np.mean(covered) <= 0.95


def test_conformal_quantile_small_sample_is_infinite():
    assert conformal_quantile(np.array([0.5, 1.0]), 0.1) == float("inf")


def test_range_bins_and_table_roundtrip(tmp_path):
    assert [range_bin(r) for r in (3, 15, 29.9, 45, 80)] == [0, 1, 1, 2, 2]
    t = ConformalTable(0.1, [0, 15, 30, 50], {"car": [0.5, 1.0, 2.0]}, {"car": [1.0, 1.5, 2.0]},
                       {"car": [[0.0, 1.0], [0.1, 0.9]]}, {"x": 1})
    t.save(tmp_path / "t.json")
    u = ConformalTable.load(tmp_path / "t.json")
    assert u.position_radius("car", 20) == 1.0 and u.velocity_radius("car", 40) == 2.0
    assert abs(u.calibrated_score("car", 0.5) - 0.5) < 1e-9


def test_isotonic_calibration_reduces_ece():
    rng = np.random.default_rng(1)
    s = rng.uniform(0, 1, 4000)
    y = (rng.uniform(0, 1, 4000) < s ** 3).astype(float)   # raw scores are over-confident
    x, k = isotonic_knots(s, y)
    assert expected_calibration_error(np.interp(s, x, k), y) < expected_calibration_error(s, y) / 3
