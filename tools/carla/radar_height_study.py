#!/usr/bin/env python3
"""Share of CARLA radar detections that are road-surface returns (height above the road).

Example (dev container): python tools/carla/radar_height_study.py --bag outputs/carla/sim_bag_30s --mount-z 0.6
"""
import argparse
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag", default="outputs/carla/sim_bag_30s")
    ap.add_argument("--mount-z", type=float, default=0.6, help="radar height above the road (m)")
    a = ap.parse_args()
    heights, scans = [], 0
    with AnyReader([Path(a.bag)], default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as r:
        conns = [c for c in r.connections if c.topic.endswith("point_cloud")]
        for c, _, raw in r.messages(connections=conns):
            m = r.deserialize(raw, c.msgtype)
            scans += 1
            n = m.width * m.height
            if n:
                pts = np.frombuffer(bytes(m.data), np.float32).reshape(n, m.point_step // 4)
                heights.append(pts[:, 2] + a.mount_z)
    h = np.concatenate(heights)
    print(f"{len(h)} detections in {scans} scans ({len(h) / scans:.1f} per scan)")
    for lim in (0.1, 0.2, 0.3, 0.5):
        print(f"  height above road < {lim:.1f} m: {100 * np.mean(h < lim):5.1f} %")
    print(f"per scan with road returns (< 0.2 m) removed: {np.sum(h >= 0.2) / scans:.1f}  (nuScenes: 62)")


if __name__ == "__main__":
    main()
