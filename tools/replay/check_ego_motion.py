"""Record /ego/twist from the C++ ego_motion node during a replay and check it.

1. Equivalence: the same recording is run through the Python reference EKF (perception/rcf/ego/ekf.py)
   offline, with the same calibration; node and reference are compared at equal measurement stamps.
2. Accuracy: node speed and yaw rate against the CAN 'pose' reference (/vehicle/twist in the recording).
3. Throughput: how many measurements reached the node and came back.

Stops after --idle seconds without new /ego/twist messages (once the first arrived) or after --timeout.

Example (inside the dev container, ROS sourced; normally started by run_ego_motion_replay.sh):
    python tools/replay/check_ego_motion.py --bag outputs/mcap/scene-0061
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import TwistWithCovarianceStamped
from rclpy.qos import QoSProfile
from rosbags.highlevel import AnyReader

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "perception"))
from rcf.ego.ekf import run_ekf  # noqa: E402

# must match the node's default parameters (rcf_ego_motion/vehicle_signals.hpp)
RADIUS, DELAY, RATIO, OFFSET, WHEELBASE, IMU_SIGN = 0.302, 0.0, 15.01, 0.0157, 2.588, 1.0


def stamp_s(st) -> float:
    return st.sec + st.nanosec * 1e-9


def offline_reference(bag: Path):
    events, ref_t, ref_v, ref_r = [], [], [], []
    with AnyReader([bag]) as reader:
        conns = [c for c in reader.connections if c.topic in ("/vehicle/wheel_speeds", "/vehicle/imu",
                                                                "/vehicle/steering", "/vehicle/twist")]
        for conn, _, raw in reader.messages(connections=conns):
            m = reader.deserialize(raw, conn.msgtype)
            t = stamp_s(m.header.stamp)
            if conn.topic == "/vehicle/wheel_speeds" and len(m.velocity) >= 4:
                v = 0.5 * (m.velocity[2] + m.velocity[3]) * 2.0 * np.pi * RADIUS / 60.0
                events.append((t - DELAY, "wheel", float(v)))
            elif conn.topic == "/vehicle/imu":
                events.append((t, "imu", IMU_SIGN * float(m.angular_velocity.z)))
            elif conn.topic == "/vehicle/steering" and len(m.position):
                events.append((t, "bicycle", float(np.tan((m.position[0] - OFFSET) / RATIO) / WHEELBASE)))
            elif conn.topic == "/vehicle/twist":
                ref_t.append(t)
                ref_v.append(m.twist.linear.x)
                ref_r.append(m.twist.angular.z)
    if not any(k == "imu" for _, k, _ in events):
        raise SystemExit("recording has no /vehicle/imu: regenerate it with tools/data/scene_to_mcap.py")
    t, x, _ = run_ekf(events)   # events in recording order, as published
    return events, t, x, np.array(ref_t), np.array(ref_v), np.array(ref_r)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bag", default="outputs/mcap/scene-0061")
    ap.add_argument("--idle", type=float, default=3.0)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--out", default="outputs/replay")
    args = ap.parse_args()
    bag = Path(args.bag)

    rclpy.init()
    node = rclpy.create_node("ego_motion_check")
    got = []
    node.create_subscription(TwistWithCovarianceStamped, "/ego/twist",
                             lambda m: got.append((stamp_s(m.header.stamp), m.twist.twist.linear.x,
                                                   m.twist.twist.angular.z, time.monotonic())),
                             QoSProfile(depth=1000))
    print("check_ego_motion: listening on /ego/twist ...", flush=True)
    start = time.monotonic()
    max_publishers = 0
    while time.monotonic() - start < args.timeout:
        rclpy.spin_once(node, timeout_sec=0.1)
        max_publishers = max(max_publishers, node.count_publishers("/ego/twist"))
        if got and time.monotonic() - got[-1][3] > args.idle:
            break
    node.destroy_node()
    rclpy.shutdown()
    if not got:
        raise SystemExit("no /ego/twist received: is ego_motion_node running and the replay publishing?")

    if max_publishers > 1:
        print(f"WARNING: {max_publishers} publishers on /ego/twist (another ego_motion node is running, e.g. a "
              "leftover container: 'docker ps'). Results mix their outputs.")
    events, t_ref, x_ref, ref_t, ref_v, ref_r = offline_reference(bag)
    node_arr = np.array([g[:3] for g in got])
    ref_by_stamp = {round(t * 1e6): (v, r) for t, v, r in zip(t_ref, x_ref[:, 0], x_ref[:, 1])}
    diffs = [(abs(v - ref_by_stamp[k][0]), abs(r - ref_by_stamp[k][1]))
             for t, v, r in node_arr if (k := round(t * 1e6)) in ref_by_stamp]
    d = np.array(diffs) if diffs else np.zeros((0, 2))

    def rmse(t, y, rt, ry):
        yi = np.interp(rt, t, y)
        ok = (rt >= t[0]) & (rt <= t[-1])
        return float(np.sqrt(np.mean((yi[ok] - ry[ok]) ** 2)))

    order = np.argsort(node_arr[:, 0])
    res = {
        "bag": str(bag), "publishers_on_ego_twist": max_publishers, "measurements_in_recording": len(events), "reference_outputs": len(t_ref),
        "node_outputs": len(got), "matched_stamps": len(d),
        "max_abs_diff_speed_mps": float(d[:, 0].max()) if len(d) else None,
        "max_abs_diff_yaw_rate_radps": float(d[:, 1].max()) if len(d) else None,
        "share_within_1e-6": float(np.mean(d.max(axis=1) < 1e-6)) if len(d) else None,
        "speed_rmse_vs_can_pose_node": rmse(node_arr[order, 0], node_arr[order, 1], ref_t, ref_v),
        "speed_rmse_vs_can_pose_python": rmse(t_ref, x_ref[:, 0], ref_t, ref_v),
        "yaw_rate_rmse_vs_can_pose_node": rmse(node_arr[order, 0], node_arr[order, 2], ref_t, ref_r),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"ego_motion_{bag.name}.json").write_text(json.dumps(res, indent=2))
    print("\nC++ ego_motion node on replay vs Python reference")
    print(f"  measurements in recording {res['measurements_in_recording']}, Python outputs "
          f"{res['reference_outputs']}, node outputs {res['node_outputs']}, matched {res['matched_stamps']}")
    if len(d):
        print(f"  max |node - Python|: speed {res['max_abs_diff_speed_mps']:.2e} m/s, yaw rate "
              f"{res['max_abs_diff_yaw_rate_radps']:.2e} rad/s; {res['share_within_1e-6']:.1%} of stamps within 1e-6")
    print(f"  speed RMSE vs CAN pose: node {res['speed_rmse_vs_can_pose_node']:.3f} m/s, "
          f"Python {res['speed_rmse_vs_can_pose_python']:.3f} m/s; yaw rate (node) "
          f"{res['yaw_rate_rmse_vs_can_pose_node']:.4f} rad/s")
    print(f"Saved {out}/ego_motion_{bag.name}.json")


if __name__ == "__main__":
    main()
