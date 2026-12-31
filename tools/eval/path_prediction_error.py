#!/usr/bin/env python3
"""How wrong is constant-curvature path prediction on real drives? (sizes the ADR-0021 follow-up)

For every 0.5 s of every nuScenes CAN 'pose' stream (50 Hz true pose, speed, yaw rate) at speed > --min-speed:
predict the path as a circle of curvature kappa = yaw_rate / speed (what the AEB does, small-angle form
y = kappa x^2 / 2) and compare with where the vehicle actually was after 20..60 m of travel.
Splits by what the AEB knows at decision time: speed, and how steady kappa was over the last second.
Writes outputs/eval/path_prediction_error.json.
Example (dev container): python tools/eval/path_prediction_error.py
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

DIST = (20.0, 30.0, 40.0, 50.0, 60.0)


def yaw_of(q):  # (w, x, y, z)
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--can", default="/datasets/nuscenes/can_bus")
    ap.add_argument("--min-speed", type=float, default=8.3, help="m/s (30 km/h)")
    ap.add_argument("--step", type=float, default=0.5, help="s between prediction start points")
    ap.add_argument("--steady", type=float, default=0.001, help="max std of kappa over the last 1 s, 1/m")
    ap.add_argument("--out", default="outputs/eval/path_prediction_error.json")
    a = ap.parse_args()
    rows = []  # distance, speed, |kappa|, kappa std over last 1 s, lateral error
    files = sorted(Path(a.can).glob("scene-*_pose.json"))
    for f in files:
        msgs = json.loads(f.read_text())
        if len(msgs) < 100:
            continue
        t = np.array([m["utime"] for m in msgs]) * 1e-6
        P = np.array([m["pos"][:2] for m in msgs])
        yaw = np.array([yaw_of(m["orientation"]) for m in msgs])
        v = np.array([m["vel"][0] for m in msgs])
        wz = np.array([m["rotation_rate"][2] for m in msgs])
        k = wz / np.maximum(v, 1.0)
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        next_t = t[0] + 1.0                      # need 1 s of history for the steadiness measure
        for i in range(len(t)):
            if t[i] < next_t or v[i] < a.min_speed:
                continue
            next_t = t[i] + a.step
            i0 = np.searchsorted(t, t[i] - 1.0)
            kstd = float(np.std(k[i0:i + 1]))
            c, sn = math.cos(yaw[i]), math.sin(yaw[i])
            for d in DIST:
                j = np.searchsorted(s, s[i] + d)
                if j >= len(s):
                    break
                dx, dy = P[j] - P[i]
                xe, ye = c * dx + sn * dy, -sn * dx + c * dy
                rows.append((d, v[i], abs(k[i]), kstd, abs(ye - 0.5 * k[i] * xe * xe)))
    R = np.array(rows)
    groups = {
        "all": np.ones(len(R), bool),
        "speed>50kph": R[:, 1] > 13.9,
        "steady": R[:, 3] < a.steady,
        "steady & speed>50kph": (R[:, 3] < a.steady) & (R[:, 1] > 13.9),
        "steady & straight(|k|<0.002)": (R[:, 3] < a.steady) & (R[:, 2] < 0.002),
    }
    res = {"scenes_with_can_pose": len(files), "steady_threshold_1pm": a.steady}
    print(f"{len(files)} CAN pose streams; steady = kappa std over last 1 s < {a.steady} 1/m")
    print(f"{'group':<30}{'dist':>5}{'n':>7}{'p50':>7}{'p90':>7}{'p95':>7}{'p99':>7}")
    for g, m in groups.items():
        res[g] = {}
        for d in DIST:
            e = R[m & (R[:, 0] == d), 4]
            if len(e) < 20:
                continue
            q = {p: round(float(np.percentile(e, p)), 2) for p in (50, 90, 95, 99)}
            res[g][f"{int(d)}m"] = {"n": int(len(e)), **{f"p{p}": x for p, x in q.items()}}
            print(f"{g:<30}{int(d):>4}m{len(e):>7}{q[50]:>7}{q[90]:>7}{q[95]:>7}{q[99]:>7}")
        print()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
