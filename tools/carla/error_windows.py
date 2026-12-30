#!/usr/bin/env python3
"""Where does the ego_motion error come from? Speed / yaw-rate RMSE per time window and the worst moments."""
import argparse
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore


def sec(st):
    return st.sec + st.nanosec * 1e-9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag", default="outputs/carla/ego_check_bag")
    ap.add_argument("--window", type=float, default=10.0)
    a = ap.parse_args()
    T, E = [], []
    with AnyReader([Path(a.bag)], default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as r:
        conns = [c for c in r.connections if c.topic in ("/vehicle/twist", "/ego/twist")]
        for c, _, raw in r.messages(connections=conns):
            m = r.deserialize(raw, c.msgtype)
            if c.topic == "/vehicle/twist":
                T.append((sec(m.header.stamp), m.twist.linear.x, m.twist.angular.z))
            else:
                E.append((sec(m.header.stamp), m.twist.twist.linear.x, m.twist.twist.angular.z))
    T, E = np.array(sorted(T)), np.array(sorted(E))
    t0 = T[0, 0]
    v = np.interp(E[:, 0], T[:, 0], T[:, 1])
    w = np.interp(E[:, 0], T[:, 0], T[:, 2])
    dv, dw = E[:, 1] - v, np.degrees(E[:, 2] - w)
    te = E[:, 0] - t0
    print(f"{'window (s)':<12}{'speed RMSE':>11}{'max |err|':>10}{'yaw RMSE':>10}")
    for lo in np.arange(0, te.max(), a.window):
        sel = (te >= lo) & (te < lo + a.window)
        if sel.any():
            print(f"{lo:4.0f}-{lo + a.window:<6.0f}{np.sqrt(np.mean(dv[sel] ** 2)):>11.4f}"
                  f"{np.abs(dv[sel]).max():>10.3f}{np.sqrt(np.mean(dw[sel] ** 2)):>10.3f}")
    worst = np.argsort(-np.abs(dv))[:5]
    print("\nworst speed errors:")
    for k in sorted(worst, key=lambda k: te[k]):
        print(f"  t {te[k]:6.2f} s  truth {v[k]:6.2f}  node {E[k, 1]:6.2f}  err {dv[k]:+.3f} m/s")
    late = te > 6.0
    print(f"\nspeed RMSE after the first 6 s: {np.sqrt(np.mean(dv[late] ** 2)):.4f} m/s  "
          f"(all: {np.sqrt(np.mean(dv ** 2)):.4f})")


if __name__ == "__main__":
    main()
