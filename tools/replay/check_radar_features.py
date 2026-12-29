"""Record /radar/front/features from the C++ radar_preproc node (reference = camera) during a replay and
check it against the Python reference of the training recipe.

For every camera image the node publishes the model's radar input: causally selected scans (newest at or
before the image, at most 5, none older than 0.5 s), moved into base_link at the image time with poses it
dead-reckons from /ego/twist, 8 columns x y z rcs vx vy age dyn_prop. The reference is
rcf.data.radar_features (select_causal + build_radar_features) on the same scans with the dataset's map
poses (/tf world->base_link at the radar and camera stamps) and the exact mounting.
Expected: same scans and point count, rcs / age / dyn_prop exact, positions and velocities within
dead-reckoning error (centimetres for recent points).

Example (inside the dev container; normally started by run_radar_features_replay.sh):
    python tools/replay/check_radar_features.py --bag outputs/mcap/scene-0061
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.qos import QoSProfile
from rosbags.highlevel import AnyReader
from sensor_msgs.msg import PointCloud2

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "perception"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_radar_preproc import cloud_array, stamp_us, tf_matrix  # noqa: E402
from rcf.data.nuscenes_front import RADAR_FIELDS  # noqa: E402
from rcf.data.radar_accum import RadarSweep  # noqa: E402
from rcf.data.radar_features import COLUMNS, build_radar_features, select_causal  # noqa: E402

MAX_SCANS, MAX_AGE_S = 5, 0.5
F = {n: i for i, n in enumerate(RADAR_FIELDS)}


def load_bag(bag: Path):
    scans, world_from_ego, ego_from_radar, cams = [], {}, {}, []
    with AnyReader([bag]) as reader:
        conns = [c for c in reader.connections if c.topic in ("/radar/front/points", "/tf", "/camera/front/camera_info")]
        for conn, _, raw in reader.messages(connections=conns):
            m = reader.deserialize(raw, conn.msgtype)
            if conn.topic == "/tf":
                for tr in m.transforms:
                    us = stamp_us(tr.header.stamp)
                    if tr.child_frame_id == "base_link":
                        world_from_ego[us] = tf_matrix(tr)
                    elif tr.child_frame_id == "radar_front":
                        ego_from_radar[us] = tf_matrix(tr)
            elif conn.topic == "/camera/front/camera_info":
                cams.append(stamp_us(m.header.stamp))
            else:
                names = ["x", "y", "z", "rcs", "vx_comp", "vy_comp", "dyn_prop"]
                arr = cloud_array(m, names) if m.width else np.zeros((0, len(names)))
                pts = np.zeros((len(arr), len(RADAR_FIELDS)))
                for j, n in enumerate(names):
                    pts[:, F[n]] = arr[:, j]
                scans.append((stamp_us(m.header.stamp), pts))
    sweeps = [RadarSweep(p, us, ego_from_radar[us], world_from_ego[us]) for us, p in scans
              if us in world_from_ego and us in ego_from_radar]
    sweeps.sort(key=lambda s: -s.timestamp_us)                      # newest first
    return sweeps, world_from_ego, sorted(cams)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bag", default="outputs/mcap/scene-0061")
    ap.add_argument("--idle", type=float, default=3.0)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--out", default="outputs/replay")
    args = ap.parse_args()
    bag = Path(args.bag)

    rclpy.init()
    node = rclpy.create_node("radar_features_check")
    got, last = {}, [None]

    def on_cloud(msg):
        got[stamp_us(msg.header.stamp)] = cloud_array(msg, list(COLUMNS)) if msg.width else np.zeros((0, 8))
        last[0] = time.monotonic()

    node.create_subscription(PointCloud2, "/radar/front/features", on_cloud, QoSProfile(depth=100))
    print("check_radar_features: listening on /radar/front/features ...", flush=True)
    start, max_pub = time.monotonic(), 0
    while time.monotonic() - start < args.timeout:
        rclpy.spin_once(node, timeout_sec=0.1)
        max_pub = max(max_pub, node.count_publishers("/radar/front/features"))
        if last[0] and time.monotonic() - last[0] > args.idle:
            break
    node.destroy_node()
    rclpy.shutdown()
    if not got:
        raise SystemExit("no feature clouds received")

    sweeps, world_from_ego, cams = load_bag(bag)
    ts = [s.timestamp_us for s in sweeps]
    pos, vel, ages, exact_bad, count_bad, skipped, empty = [], [], [], 0, 0, 0, 0
    for t_cam, node_f in sorted(got.items()):
        if t_cam not in world_from_ego:
            skipped += 1
            continue
        sel = [i for i in select_causal(ts, t_cam, MAX_SCANS) if (t_cam - ts[i]) * 1e-6 <= MAX_AGE_S]
        sel = [i for k, i in enumerate(sel) if i == sel[0] + k]        # contiguous, like the node's break
        ref = build_radar_features([sweeps[i] for i in sel], world_from_ego[t_cam], t_cam)
        if len(ref) != len(node_f):
            # start of the drive: the node may not place the oldest scans before its first twist
            ok = False
            for m in range(len(sel) - 1, 0, -1):
                r2 = build_radar_features([sweeps[i] for i in sel[:m]], world_from_ego[t_cam], t_cam)
                if len(r2) == len(node_f):
                    ref, ok = r2, True
                    break
            if not ok:
                count_bad += 1
                continue
        if len(ref) == 0:
            empty += 1
            continue
        pos.append(np.hypot(*(node_f[:, :2] - ref[:, :2]).T))
        vel.append(np.hypot(*(node_f[:, 4:6] - ref[:, 4:6]).T))
        ages.append(ref[:, 6])
        exact_bad += int(np.abs(node_f[:, [3, 7]] - ref[:, [3, 7]]).max() > 0 or np.abs(node_f[:, 6] - ref[:, 6]).max() > 1e-6)
    e, v, a = np.concatenate(pos), np.concatenate(vel), np.concatenate(ages)

    def stats(x):
        return {"median": float(np.median(x)), "p95": float(np.percentile(x, 95)), "max": float(x.max())} if len(x) else {}

    by_age = {}
    for lo, hi in ((-0.01, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5)):
        mk = (a > lo) & (a <= hi)
        by_age[f"{max(lo, 0):.1f}-{hi:.1f} s"] = {"points": int(mk.sum()), "position": stats(e[mk]), "velocity": stats(v[mk])}
    res = {"bag": str(bag), "camera_images_in_bag": len(cams), "clouds_received": len(got), "clouds_compared": len(pos),
           "clouds_count_mismatch": count_bad, "clouds_skipped": skipped, "clouds_empty": empty,
           "clouds_with_rcs_age_dynprop_mismatch": exact_bad, "points_compared": int(len(e)),
           "position_error_m": stats(e), "velocity_error_mps": stats(v), "by_age": by_age, "publishers": max_pub}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"radar_features_{bag.name}.json").write_text(json.dumps(res, indent=2))
    print("\nC++ radar_preproc node (reference = camera, odometry from /ego/twist) vs Python training recipe (map poses)")
    print(f"  camera images {len(cams)}, clouds received {len(got)}, compared {len(pos)}, empty {empty}, "
          f"point-count mismatch {count_bad}, skipped {skipped}; points {len(e)}")
    print(f"  rcs / age / dyn_prop: {exact_bad} clouds with any mismatch")
    print(f"  {'age':<10}{'points':>8}{'pos median':>12}{'pos p95':>10}{'vel p95':>10}")
    for k, b in by_age.items():
        if b["points"]:
            print(f"  {k:<10}{b['points']:>8}{b['position']['median']:>11.3f}m{b['position']['p95']:>9.3f}m"
                  f"{b['velocity']['p95']:>8.3f}m/s")
    print(f"  all: position median {res['position_error_m']['median']:.3f} m, p95 {res['position_error_m']['p95']:.3f} m; "
          f"velocity p95 {res['velocity_error_mps']['p95']:.3f} m/s; publishers {max_pub}")
    print(f"Saved {out}/radar_features_{bag.name}.json")


if __name__ == "__main__":
    main()
