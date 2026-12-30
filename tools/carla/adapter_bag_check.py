#!/usr/bin/env python3
"""Run the adapter's radar conversion over a recorded CARLA drive and summarise the result (ADR-0016-0018).

The recording has no other traffic, so nearly every return should come out stationary with near-zero
compensated velocity, and about 60 detections per scan should remain after the road filter.
Example (dev container): python tools/carla/adapter_bag_check.py --bag outputs/carla/ego_check_bag
"""
import argparse
import json
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

from rcf.sim.carla_adapter import RadarConfig, convert_radar


def sec(st):
    return st.sec + st.nanosec * 1e-9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag", default="outputs/carla/ego_check_bag")
    ap.add_argument("--skip-s", type=float, default=6.0, help="exclude the first seconds (ADR-0018 rule 13)")
    ap.add_argument("--out", default="outputs/carla/adapter_bag_check.json")
    a = ap.parse_args()
    cfg = RadarConfig()
    T, scans = [], []
    with AnyReader([Path(a.bag)], default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as r:
        conns = [c for c in r.connections if c.topic in ("/vehicle/twist", "/carla/ego/front_radar/point_cloud")]
        for c, _, raw in r.messages(connections=conns):
            m = r.deserialize(raw, c.msgtype)
            if c.topic == "/vehicle/twist":
                T.append((sec(m.header.stamp), m.twist.linear.x, m.twist.linear.y, m.twist.angular.z))
            else:
                n = m.width * m.height
                pts = np.frombuffer(bytes(m.data), np.float32).reshape(n, m.point_step // 4)[:, :4] if n else np.zeros((0, 4))
                scans.append((sec(m.header.stamp), pts))
    T = np.array(sorted(T))
    t0 = T[0, 0]
    tot = {"in": 0, "absurd": 0, "ground": 0, "out": 0}
    per_scan_in, per_scan_out, vcomp, dyn, exact = [], [], [], [], 0
    for t, P in scans[1:]:                                   # first scan after spawn dropped (ADR-0018)
        if t - t0 < a.skip_s:
            continue
        k = np.argmin(np.abs(T[:, 0] - t))
        exact += int(abs(T[k, 0] - t) < 1e-6)
        cols, st = convert_radar(P, T[k, 1], T[k, 2], T[k, 3], cfg)
        for key in tot:
            tot[key] += st[key]
        per_scan_in.append(st["in"]); per_scan_out.append(st["out"])
        vcomp.append(np.hypot(cols["vx_comp"], cols["vy_comp"])); dyn.append(cols["dyn_prop"])
    vc, dp = np.concatenate(vcomp), np.concatenate(dyn)
    res = {"scans": len(per_scan_in), "twist_stamp_exact_match_pct": round(100 * exact / len(per_scan_in), 1),
           "totals": tot,
           "per_scan_median_in_out": [float(np.median(per_scan_in)), float(np.median(per_scan_out))],
           "nuscenes_per_scan_median": 62,
           "compensated_speed_mps_p50_p95_p99": [round(float(np.percentile(vc, q)), 3) for q in (50, 95, 99)],
           "dyn_prop_share_pct": {name: round(float(100 * np.mean(dp == code)), 2)
                                  for code, name in ((1, "stationary"), (0, "moving"), (2, "oncoming"))}}
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
