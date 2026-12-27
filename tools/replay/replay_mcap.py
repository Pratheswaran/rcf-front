"""Publish the messages of an MCAP recording on ROS 2 topics with their original timing.

Messages are published as the serialized bytes stored in the recording (no conversion), so the nodes
under test receive exactly what was recorded. Needs a sourced ROS 2 environment (rclpy) and the
rosbags library (dev image).

Example (inside the dev container, ROS sourced):
    python tools/replay/replay_mcap.py --bag outputs/mcap/scene-0061 --topics /vehicle/wheel_speeds /vehicle/imu
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import rclpy
from rclpy.qos import QoSProfile
from rosbags.highlevel import AnyReader
from rosidl_runtime_py.utilities import get_message


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bag", default="outputs/mcap/scene-0061")
    ap.add_argument("--topics", nargs="*", default=None, help="default: all topics")
    ap.add_argument("--rate", type=float, default=1.0, help="playback speed (2.0 = twice as fast)")
    ap.add_argument("--start-delay", type=float, default=1.0, help="seconds to let subscribers connect")
    args = ap.parse_args()

    rclpy.init()
    node = rclpy.create_node("mcap_replay")
    with AnyReader([Path(args.bag)]) as reader:
        conns = [c for c in reader.connections if args.topics is None or c.topic in args.topics]
        if not conns:
            raise SystemExit(f"none of {args.topics} in {args.bag}: {[c.topic for c in reader.connections]}")
        pubs = {c.topic: node.create_publisher(get_message(c.msgtype), c.topic, QoSProfile(depth=100))
                for c in conns}
        time.sleep(args.start_delay)
        counts = dict.fromkeys(pubs, 0)
        t0_bag = t0_wall = None
        for conn, t_ns, raw in reader.messages(connections=conns):
            if t0_bag is None:
                t0_bag, t0_wall = t_ns, time.monotonic()
            wait = (t_ns - t0_bag) * 1e-9 / args.rate - (time.monotonic() - t0_wall)
            if wait > 0:
                time.sleep(wait)
            pubs[conn.topic].publish(bytes(raw))     # serialized CDR, exactly as recorded
            counts[conn.topic] += 1
        duration = time.monotonic() - t0_wall
    print(f"replayed {sum(counts.values())} messages in {duration:.1f} s (rate {args.rate}):")
    for topic, n in sorted(counts.items()):
        print(f"  {topic:<26}{n:>6}")
    time.sleep(1.0)   # let the last messages drain
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
