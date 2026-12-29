import numpy as np

from rcf.data.nuscenes_front import RADAR_FIELDS
from rcf.data.radar_accum import RadarSweep
from rcf.data.radar_features import COLUMNS, build_radar_features, select_causal

F = {n: i for i, n in enumerate(RADAR_FIELDS)}


def test_select_causal_skips_scans_after_reference():
    ts = [1000, 900, 800, 700, 600, 500, 400]
    assert select_causal(ts, 950, 5) == [1, 2, 3, 4, 5]
    assert select_causal(ts, 1000, 5) == [0, 1, 2, 3, 4]
    assert select_causal(ts, 300, 5) == []
    assert select_causal(ts, 450, 5) == [6]


def test_features_layout_velocity_rotation_and_age():
    pts = np.zeros((1, len(RADAR_FIELDS)))
    pts[0, [F["x"], F["rcs"], F["vx_comp"], F["dyn_prop"]]] = [10.0, 7.0, 2.0, 3.0]
    sweep = RadarSweep(pts, 0, np.eye(4), np.eye(4))
    ref = np.eye(4)
    ref[:2, :2] = [[0, -1], [1, 0]]               # car turned +90 deg by the reference time
    f = build_radar_features([sweep], ref, 100_000)
    assert f.shape == (1, len(COLUMNS)) and f.dtype == np.float32
    assert np.allclose(f[0, 4:6], [0.0, -2.0], atol=1e-6)    # forward velocity now points right
    assert np.isclose(f[0, 6], 0.1)                          # age 100 ms
    assert f[0, 3] == 7.0 and f[0, 7] == 3.0                 # rcs and dyn_prop passed through
