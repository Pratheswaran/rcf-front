"""Write golden input/output files for the C++ port of the radar health checks (v1.1, REQ_SYS_007/008).

Synthetic sequences only (no dataset content, committed, used in CI):
  * consistency: speed pairs with jittered timing, radar gaps, NaNs and the injected faults of
    tools/ego/consistency_study.py (tyre +8 %, 2 s and 0.6 s slip, frozen wheels) -> state after every update
  * misalignment: per-scan angles / speeds / yaw rates incl. rejected scans -> used flag and estimate after each
  * geometry: expected sensor velocity and scan angle for random mounts, yaw rates and velocities (incl. wrap)
Plain-text format:
    rcf_golden radar_health 1
    cons <name> <n>            then n lines: <t> <v_can> <v_radar> <state 0/1/2>   (nan allowed)
    mis <name> <n>             then n lines: <angle> <speed> <yaw_rate> <used 0/1> <estimate or nan>
    geo <n>                    then n lines: <v> <w> <mx> <my> <r00> <r01> <r10> <r11> <mvx> <mvy> <ex> <ey> <angle>
Example: python tools/golden/make_radar_health_golden.py   (writes ros2_ws/src/rcf_ego_motion/test/golden/radar_health_synthetic.txt)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "perception"))

from rcf.ego.consistency import INCONSISTENT, OK, PENDING, ConsistencyMonitor  # noqa: E402
from rcf.ego.misalignment import (  # noqa: E402
    MisalignmentEstimator, expected_sensor_velocity, rot2, scan_angle,
)

OUT = Path("ros2_ws/src/rcf_ego_motion/test/golden/radar_health_synthetic.txt")
CODE = {OK: 0, PENDING: 1, INCONSISTENT: 2}


def f(x):
    return "nan" if x is None or not np.isfinite(x) else repr(float(x))


def cons_case(rng, name, n=400):
    t = np.cumsum(rng.uniform(0.06, 0.09, n)) + 3.0
    for k in rng.choice(n, 3, replace=False):          # radar gaps longer than 0.5 s
        t[k:] += rng.uniform(0.4, 0.9)
    v = np.clip(8 + np.cumsum(rng.normal(0, 0.05, n)), 0, None)
    radar = v + rng.normal(0, 0.12, n)
    can = v + rng.normal(0, 0.05, n)
    on = t[0] + 0.5 * (t[-1] - t[0])
    if name == "tyre8":
        can = can * 1.08
    elif name == "slip2":
        can[(t >= on) & (t < on + 2.0)] += 2.0
    elif name == "slip06":
        can[(t >= on) & (t < on + 0.6)] += 2.0
    elif name == "frozen":
        k = np.searchsorted(t, on)
        can[k:] = can[k]
        radar[k:] += np.linspace(0, 3, n - k)
    elif name == "flicker":                             # error around the threshold
        can = radar + rng.choice([0.3, 0.7], n)
    nan = rng.random(n) < 0.03
    radar = np.where(nan, np.nan, radar)
    mon = ConsistencyMonitor()
    rows = []
    for ti, c, r in zip(t, can, radar):
        s = mon.update(float(ti), float(c), None if not np.isfinite(r) else float(r))
        rows.append(f"{f(ti)} {f(c)} {f(r)} {CODE[s]}")
    return f"cons {name} {n}", rows


def mis_case(rng, name, true_deg, n=300):
    est = MisalignmentEstimator()
    rows = []
    for _ in range(n):
        speed = float(rng.uniform(0, 15))
        yaw = float(rng.normal(0, 0.1))
        ang = float(np.radians(true_deg) + rng.normal(0, 0.02 + 0.2 / max(speed, 0.5)))
        if rng.random() < 0.03:
            ang = float("nan")
        elif rng.random() < 0.03:
            ang = float(np.radians(rng.choice([-15, 15])))
        used = est.update(ang, speed, yaw)
        rows.append(f"{f(ang)} {f(speed)} {f(yaw)} {int(used)} {f(est.estimate())}")
    return f"mis {name} {n}", rows


def geo_rows(rng, n=200):
    rows = []
    for _ in range(n):
        v, w = float(rng.uniform(-2, 20)), float(rng.normal(0, 0.3))
        m = rng.normal(0, 2, 2)
        R = rot2(float(rng.uniform(-np.pi, np.pi)))
        vm = rng.normal(0, 10, 2)
        e = expected_sensor_velocity(v, w, m, R)
        a = scan_angle(e, vm)
        rows.append(" ".join(f(x) for x in (v, w, m[0], m[1], R[0, 0], R[0, 1], R[1, 0], R[1, 1],
                                            vm[0], vm[1], e[0], e[1], a)))
    return rows


def main():
    rng = np.random.default_rng(7)
    lines = ["rcf_golden radar_health 1"]
    for name in ("nominal", "tyre8", "slip2", "slip06", "frozen", "flicker"):
        head, rows = cons_case(rng, name)
        lines += [head] + rows
    for name, deg in (("zero", 0.0), ("plus2", 2.0), ("minus3", -3.0), ("plus05", 0.5)):
        head, rows = mis_case(rng, name, deg)
        lines += [head] + rows
    g = geo_rows(rng)
    lines += [f"geo {len(g)}"] + g
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"written {OUT} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
