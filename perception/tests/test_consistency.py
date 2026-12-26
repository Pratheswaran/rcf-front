"""Tests for the CAN-vs-radar consistency monitor (REQ_SYS_008)."""
import numpy as np

from rcf.ego.consistency import INCONSISTENT, OK, ConsistencyMonitor


def _run(diff_fn, T=6.0, dt=0.077, gaps=()):
    mon = ConsistencyMonitor()
    out = []
    for t in np.arange(0, T, dt):
        v_radar = None if any(a <= t < b for a, b in gaps) else 8.0
        out.append((t, mon.update(t, 8.0 + diff_fn(t), v_radar)))
    return out


def _first(out, state):
    return next((t for t, s in out if s == state), None)


def test_agreement_never_flags():
    assert _first(_run(lambda t: 0.3), INCONSISTENT) is None


def test_long_disagreement_flags_just_after_one_second():
    out = _run(lambda t: 1.0 if t >= 2.0 else 0.0)
    t_flag = _first(out, INCONSISTENT)
    assert t_flag is not None and 1.0 < t_flag - 2.0 <= 1.0 + 0.08


def test_short_burst_does_not_flag():
    assert _first(_run(lambda t: 2.0 if 2.0 <= t < 2.8 else 0.0), INCONSISTENT) is None


def test_hysteresis_clears_after_agreement():
    out = _run(lambda t: 1.0 if 1.0 <= t < 3.0 else 0.0, T=8.0)
    states = dict(out)
    assert any(s == INCONSISTENT for s in states.values()) and out[-1][1] == OK


def test_radar_gap_restarts_timer():
    # 0.8 s of disagreement, a 1 s radar gap, then 0.8 s more: never 1 s continuous -> no flag
    out = _run(lambda t: 1.0 if 1.0 <= t < 3.6 else 0.0, gaps=[(1.8, 2.8)])
    assert _first(out, INCONSISTENT) is None
