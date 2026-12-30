#!/usr/bin/env python3
"""Summarise a CARLA rosbag: topics, rates (from message stamps), frames, image and radar formats, tf tree.

Example (dev container): python tools/carla/inspect_sim_bag.py --bag outputs/carla/sim_bag_30s
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore


def sec(st):
    return st.sec + st.nanosec * 1e-9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag", default="outputs/carla/sim_bag_30s")
    a = ap.parse_args()
    stamps, frames, info = defaultdict(list), defaultdict(set), {}
    tf_edges, radar, radar_fields = set(), [], None
    with AnyReader([Path(a.bag)], default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as r:
        for c, _, raw in r.messages():
            m = r.deserialize(raw, c.msgtype)
            t = c.topic
            if hasattr(m, "header"):
                stamps[t].append(sec(m.header.stamp))
                frames[t].add(m.header.frame_id)
            if c.msgtype == "sensor_msgs/msg/Image" and t not in info:
                info[t] = f"{m.width}x{m.height} {m.encoding} step {m.step}"
            elif c.msgtype == "sensor_msgs/msg/CameraInfo" and t not in info:
                k = np.array(m.k).reshape(3, 3)
                info[t] = f"{m.width}x{m.height} fx {k[0,0]:.1f} fy {k[1,1]:.1f} cx {k[0,2]:.1f} cy {k[1,2]:.1f}"
            elif c.msgtype == "sensor_msgs/msg/PointCloud2":
                if radar_fields is None:
                    radar_fields = [f.name for f in m.fields]
                    info[t] = "fields " + ",".join(f"{f.name}@{f.offset}" for f in m.fields) + \
                              f" step {m.point_step}"
                n = m.width * m.height
                if n:
                    radar.append(np.frombuffer(bytes(m.data), np.float32).reshape(n, m.point_step // 4))
            elif c.msgtype == "sensor_msgs/msg/Imu" and t not in info:
                info[t] = (f"wz {m.angular_velocity.z:+.4f} rad/s, ax {m.linear_acceleration.x:+.3f}, "
                           f"az {m.linear_acceleration.z:+.3f} m/s2")
            elif c.msgtype == "tf2_msgs/msg/TFMessage":
                for tr in m.transforms:
                    tf_edges.add((tr.header.frame_id, tr.child_frame_id))
            elif c.msgtype == "rosgraph_msgs/msg/Clock":
                stamps[t].append(sec(m.clock))
    print(f"{'topic':<40}{'msgs':>6}{'Hz(sim)':>9}  frames / format")
    for t in sorted(stamps):
        s = np.array(sorted(stamps[t]))
        hz = (len(s) - 1) / (s[-1] - s[0]) if len(s) > 1 and s[-1] > s[0] else float("nan")
        print(f"{t:<40}{len(s):>6}{hz:>9.2f}  {','.join(sorted(frames[t])) or '-'}  {info.get(t, '')}")
    print("\ntf edges (parent -> child):")
    for p, ch in sorted(tf_edges):
        print(f"  {p} -> {ch}")
    if radar:
        R = np.concatenate(radar)
        print(f"\nradar: {len(R)} detections in {len(radar)} scans")
        for i, name in enumerate(radar_fields):
            col = R[:, i]
            print(f"  {name:<9} min {col.min():9.3f}  median {np.median(col):9.3f}  max {col.max():9.3f}")
        if "velocity" in radar_fields:
            v = R[:, radar_fields.index("velocity")]
            print(f"  velocity < 0 in {100 * np.mean(v < 0):.1f} % of detections "
                  f"(the car drives forward, so static objects should all share one sign)")


if __name__ == "__main__":
    main()
