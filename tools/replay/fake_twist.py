#!/usr/bin/env python3
"""Stand-in for ego_motion_node in a replay, to test the REQ_SYS_016 checks of the safety monitor (Week 13).

Publishes /ego/twist at --rate Hz, stamped with the replay's own clock (the newest camera / radar stamp seen
plus the wall time since), with --base-speed m/s, except between --start and --start + --duration seconds after the
first camera frame of the recording:
  overspeed   publishes --over-speed instead (above the 70 km/h ODD limit)  -> monitor must report UNAVAILABLE
  loss        publishes nothing (ego-motion input lost)                      -> monitor watchdog after 0.2 s
--fault-out writes the fault window in the format of tools/replay/inject_faults.py so check_monitor.py measures
detection latency and recovery; --write-only writes it and exits.
Example (run_monitor_replay.sh does this with EGO_FAKE=overspeed|loss):
  python tools/replay/fake_twist.py --bag outputs/mcap/scene-0061 --profile loss
"""
import argparse
import json
import time
from pathlib import Path

from rosbags.highlevel import AnyReader

CAM = "/camera/front/image/compressed"


def first_camera_ns(bag: Path) -> int:
    with AnyReader([bag]) as reader:
        conns = [c for c in reader.connections if c.topic == CAM]
        for conn, _, raw in reader.messages(connections=conns):
            st = reader.deserialize(raw, conn.msgtype).header.stamp
            return int(st.sec) * 1_000_000_000 + int(st.nanosec)
    raise SystemExit("no camera frame in the recording")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag", default="outputs/mcap/scene-0061")
    ap.add_argument("--profile", choices=("overspeed", "loss"), required=True)
    ap.add_argument("--start", type=float, default=8.0)
    ap.add_argument("--duration", type=float, default=3.0)
    ap.add_argument("--base-speed", type=float, default=8.0, help="m/s outside the window")
    ap.add_argument("--over-speed", type=float, default=22.2, help="m/s in the window (80 km/h)")
    ap.add_argument("--rate", type=float, default=50.0)
    ap.add_argument("--fault-out", default=None)
    ap.add_argument("--write-only", action="store_true")
    a = ap.parse_args()
    t0 = first_camera_ns(Path(a.bag))
    on, off = t0 + int(a.start * 1e9), t0 + int((a.start + a.duration) * 1e9)
    if a.fault_out:
        Path(a.fault_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.fault_out).write_text(json.dumps({"fault": f"ego_{a.profile}", "bag": a.bag, "first_affected_ns": on,
                                                 "last_affected_ns": off, "source": "tools/replay/fake_twist.py"}))
    if a.write_only:
        return

    import rclpy
    from geometry_msgs.msg import TwistWithCovarianceStamped
    from rclpy.qos import QoSProfile
    from sensor_msgs.msg import CompressedImage, PointCloud2

    rclpy.init()
    node = rclpy.create_node("fake_twist")
    pub = node.create_publisher(TwistWithCovarianceStamped, "/ego/twist", QoSProfile(depth=50))
    clock = {"stamp": None, "wall": None}

    def seen(msg):
        s = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
        if clock["stamp"] is None or s > clock["stamp"]:
            clock["stamp"], clock["wall"] = s, time.monotonic()

    node.create_subscription(CompressedImage, CAM, seen, QoSProfile(depth=20))
    node.create_subscription(PointCloud2, "/radar/front/points", seen, QoSProfile(depth=20))
    sent = skipped = 0

    def tick():
        nonlocal sent, skipped
        if clock["stamp"] is None:
            return
        now = clock["stamp"] + int((time.monotonic() - clock["wall"]) * 1e9)
        inside = on <= now < off
        if a.profile == "loss" and inside:
            skipped += 1
            return
        m = TwistWithCovarianceStamped()
        m.header.stamp.sec, m.header.stamp.nanosec = now // 1_000_000_000, now % 1_000_000_000
        m.header.frame_id = "base_link"
        m.twist.twist.linear.x = a.over_speed if (a.profile == "overspeed" and inside) else a.base_speed
        pub.publish(m)
        sent += 1

    node.create_timer(1.0 / a.rate, tick)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        print(f"fake_twist: {sent} twists sent, {skipped} ticks without (profile {a.profile})", flush=True)


if __name__ == "__main__":
    main()
