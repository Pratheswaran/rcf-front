"""Record /radar/front/accumulated from the C++ radar_preproc node during a replay and check it.

The node moves older scans with poses it dead-reckons from /ego/twist (what a vehicle has). The reference
is the Python accumulation (perception/rcf/data/radar_accum.py) on the same scans with the dataset's
map poses and exact sensor mounting from /tf in the recording. Reported per point:
  * node error: |node position - reference position| in the ground plane
  * no-compensation error: naive stacking (mode none) against the same reference, for scale
broken down by point age (how old the scan was).

Example (inside the dev container, ROS sourced; normally started by run_radar_preproc_replay.sh):
    python tools/replay/check_radar_preproc.py --bag outputs/mcap/scene-0061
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
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import PointCloud2

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "perception"))
from rcf.data.radar_accum import RadarSweep, _VX, _VY, accumulate  # noqa: E402

MAX_SCANS, MAX_AGE_S = 5, 0.5


def stamp_us(st) -> int:
    return int(st.sec) * 1_000_000 + int(st.nanosec) // 1000


def cloud_array(msg, names):
    """PointCloud2 (float32 fields) -> (N, len(names)) array, by field name."""
    off = {f.name: f.offset for f in msg.fields}
    raw = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(-1, msg.point_step)
    return np.stack([raw[:, off[n]:off[n] + 4].copy().view(np.float32).ravel() for n in names], axis=1)


def tf_matrix(tr):
    T = np.eye(4)
    q = tr.transform.rotation
    T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    T[:3, 3] = [tr.transform.translation.x, tr.transform.translation.y, tr.transform.translation.z]
    return T


def load_reference_scans(bag: Path):
    scans, world_from_ego, ego_from_radar = [], {}, {}
    with AnyReader([bag]) as reader:
        conns = [c for c in reader.connections if c.topic in ("/radar/front/points", "/tf")]
        for conn, _, raw in reader.messages(connections=conns):
            m = reader.deserialize(raw, conn.msgtype)
            if conn.topic == "/tf":
                for tr in m.transforms:
                    us = stamp_us(tr.header.stamp)
                    if tr.child_frame_id == "base_link":
                        world_from_ego[us] = tf_matrix(tr)
                    elif tr.child_frame_id == "radar_front":
                        ego_from_radar[us] = tf_matrix(tr)
            else:
                pts = np.zeros((m.width * m.height, 18))
                arr = cloud_array(m, ["x", "y", "z", "vx_comp", "vy_comp"]) if m.width else np.zeros((0, 5))
                pts[:, :3], pts[:, _VX], pts[:, _VY] = arr[:, :3], arr[:, 3], arr[:, 4]
                scans.append((stamp_us(m.header.stamp), pts))
    out = []
    for us, pts in scans:
        if us in world_from_ego and us in ego_from_radar:
            out.append(RadarSweep(pts, us, ego_from_radar[us], world_from_ego[us]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bag", default="outputs/mcap/scene-0061")
    ap.add_argument("--idle", type=float, default=3.0)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--out", default="outputs/replay")
    args = ap.parse_args()
    bag = Path(args.bag)

    rclpy.init()
    node = rclpy.create_node("radar_preproc_check")
    got = {}
    last = [None]

    def on_cloud(msg):
        got[stamp_us(msg.header.stamp)] = cloud_array(msg, ["x", "y", "z", "age"]) if msg.width else np.zeros((0, 4))
        last[0] = time.monotonic()

    node.create_subscription(PointCloud2, "/radar/front/accumulated", on_cloud, QoSProfile(depth=100))
    print("check_radar_preproc: listening on /radar/front/accumulated ...", flush=True)
    start, max_pub = time.monotonic(), 0
    while time.monotonic() - start < args.timeout:
        rclpy.spin_once(node, timeout_sec=0.1)
        max_pub = max(max_pub, node.count_publishers("/radar/front/accumulated"))
        if last[0] and time.monotonic() - last[0] > args.idle:
            break
    node.destroy_node()
    rclpy.shutdown()
    if not got:
        raise SystemExit("no accumulated clouds received")
    if max_pub > 1:
        print(f"WARNING: {max_pub} publishers on /radar/front/accumulated; results mix their outputs")

    ref = load_reference_scans(bag)
    index = {s.timestamp_us: i for i, s in enumerate(ref)}
    errs, errs_none, ages, skipped = [], [], [], 0
    for us, node_pts in sorted(got.items()):
        k = index.get(us)
        if k is None:
            skipped += 1
            continue
        # the same scans as the node: newest first, at most MAX_SCANS, none older than MAX_AGE_S
        cands = [ref[j] for j in range(k, max(-1, k - MAX_SCANS), -1) if (us - ref[j].timestamp_us) * 1e-6 <= MAX_AGE_S]
        sweeps = None
        for m in range(len(cands), 0, -1):          # the node may have used fewer (start of the drive)
            if sum(len(s.points) for s in cands[:m]) == len(node_pts):
                sweeps = cands[:m]
                break
        if sweeps is None:
            skipped += 1
            continue
        xyz, age = accumulate(sweeps, ref[k].world_from_ego, us, "ego+velocity")
        xyz_none, _ = accumulate(sweeps, ref[k].world_from_ego, us, "none")
        errs.append(np.hypot(*(node_pts[:, :2] - xyz[:, :2]).T))
        errs_none.append(np.hypot(*(xyz_none[:, :2] - xyz[:, :2]).T))
        ages.append(age)
    e, en, a = np.concatenate(errs), np.concatenate(errs_none), np.concatenate(ages)

    def stats(x):
        return {"median": float(np.median(x)), "p95": float(np.percentile(x, 95)), "max": float(x.max())} if len(x) else {}

    by_age = {}
    for lo, hi in ((-0.01, 0.05), (0.05, 0.15), (0.15, 0.25), (0.25, 0.5)):
        mk = (a > lo) & (a <= hi)
        by_age[f"{max(lo, 0):.2f}-{hi:.2f} s"] = {"points": int(mk.sum()), "node": stats(e[mk]), "no_comp": stats(en[mk])}
    res = {"bag": str(bag), "clouds_received": len(got), "clouds_compared": len(errs), "clouds_skipped": skipped,
           "points_compared": int(len(e)), "node_error_m": stats(e), "no_compensation_error_m": stats(en),
           "by_age": by_age, "publishers": max_pub}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"radar_preproc_{bag.name}.json").write_text(json.dumps(res, indent=2))
    print("\nC++ radar_preproc node (odometry from /ego/twist) vs Python accumulation with map poses")
    print(f"  clouds received {len(got)}, compared {len(errs)}, skipped {skipped}; points compared {len(e)}")
    print(f"  {'scan age':<12}{'points':>8}{'node median':>13}{'node p95':>10}{'no-comp p95':>13}")
    for k, v in by_age.items():
        if v["points"]:
            print(f"  {k:<12}{v['points']:>8}{v['node']['median']:>12.3f}m{v['node']['p95']:>9.3f}m"
                  f"{v['no_comp']['p95']:>12.3f}m")
    print(f"  all points: node median {res['node_error_m']['median']:.3f} m, p95 {res['node_error_m']['p95']:.3f} m, "
          f"max {res['node_error_m']['max']:.3f} m; without compensation p95 {res['no_compensation_error_m']['p95']:.3f} m")
    print(f"Saved {out}/radar_preproc_{bag.name}.json")


if __name__ == "__main__":
    main()
