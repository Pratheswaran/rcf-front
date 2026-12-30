"""Record the C++ tracker_node's output during a replay and check it against the Python reference
(perception/rcf/track) run on exactly the node's inputs (Week 10: tracker node vs Python).

Recorded: /perception/objects (the detections the node received), /tracker/ego_odometry (the dead-reckoned
pose and ego twist the node used at each frame) and /perception/tracks. The Python tracker then processes
the same detections with the same poses; base_link <-> world conversions and the output fields mirror
ros2_ws/src/rcf_tracker/src/frames.cpp line by line. Every frame must give the same tracks (IDs, class,
confirmation, age) and the same values within tolerance (float32 message fields: position 1e-4 m,
velocity 1e-4 m/s, covariances relative to the matrix scale 1e-5, existence relative 1e-5, TTC 1e-4 s or both infinite).

Example (inside the dev container; normally started by run_tracker_replay.sh):
    python tools/replay/check_tracker.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import QoSProfile
from rcf_msgs.msg import DetectedObjectArray, TrackedObjectArray

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "perception"))
from rcf.track import Det, Track, Tracker  # noqa: E402
from rcf.track.tracker import time_to_collision  # noqa: E402
from rcf.track.ukf import wrap  # noqa: E402


def rot(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def det_to_world(o, pose):
    """DetectedObject (base_link) -> Det in the odom frame (frames.cpp detToWorld)."""
    x, y, yaw = pose
    R = rot(yaw)
    p = R @ np.array([o.position.x, o.position.y]) + np.array([x, y])
    v = R @ np.array([o.velocity.x, o.velocity.y])
    return Det(float(p[0]), float(p[1]), float(v[0]), float(v[1]), int(o.classification), float(o.score),
               float(o.position_covariance[0]), float(o.velocity_covariance[0]),
               (float(o.size.x), float(o.size.y), float(o.size.z)), float(o.yaw) + yaw)


def velocity_covariance(tr):
    x, P = tr.kf.x, tr.kf.P
    if tr.model == "cv":
        return P[2:4, 2:4]
    c, s, v = math.cos(x[3]), math.sin(x[3]), x[2]
    J = np.array([[c, -v * s], [s, v * c]])
    return J @ P[2:4, 2:4] @ J.T


def track_to_base(tr, pose, ego_v, ego_w):
    """Track -> base_link output fields (frames.cpp trackToBase)."""
    x, y, yaw = pose
    R = rot(yaw)
    r = R.T @ (tr.position - np.array([x, y]))
    v = R.T @ tr.velocity
    rel_vx = v[0] - ego_v + ego_w * r[1]
    return {"id": tr.id, "cls": tr.cls, "confirmed": tr.confirmed, "age": tr.age, "existence": tr.existence,
            "x": r[0], "y": r[1], "yaw": float(wrap(tr.box_yaw - yaw)), "vx": v[0], "vy": v[1],
            "yaw_rate": tr.yaw_rate, "pos_cov": (R.T @ tr.kf.P[:2, :2] @ R).ravel(),
            "vel_cov": (R.T @ velocity_covariance(tr) @ R).ravel(),
            "ttc": time_to_collision(r, (rel_vx, 0.0), tr.size[0], tr.size[1])}


def stamp_ns(h):
    return h.stamp.sec * 1_000_000_000 + h.stamp.nanosec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--min-score", type=float, default=0.3)
    ap.add_argument("--output-max-misses", type=int, default=0)
    ap.add_argument("--idle", type=float, default=5.0)
    ap.add_argument("--timeout", type=float, default=240.0)
    ap.add_argument("--out", default="outputs/replay/tracker_check.json")
    args = ap.parse_args()

    rclpy.init()
    node = rclpy.create_node("check_tracker")
    objs, odos, trks, last = {}, {}, {}, [0.0]

    def keep(store):
        def cb(m):
            store[stamp_ns(m.header)] = m
            last[0] = time.monotonic()
        return cb

    q = QoSProfile(depth=200)
    node.create_subscription(DetectedObjectArray, "/perception/objects", keep(objs), q)
    node.create_subscription(Odometry, "/tracker/ego_odometry", keep(odos), q)
    node.create_subscription(TrackedObjectArray, "/perception/tracks", keep(trks), q)
    t_start = time.monotonic()
    while time.monotonic() - t_start < args.timeout:
        rclpy.spin_once(node, timeout_sec=0.1)
        if last[0] and time.monotonic() - last[0] > args.idle:
            break
    node.destroy_node()
    rclpy.shutdown()

    stamps = sorted(set(objs) & set(odos) & set(trks))
    print(f"recorded: objects {len(objs)}, odometry {len(odos)}, tracks {len(trks)}; complete frames {len(stamps)}")
    if not stamps:
        sys.exit("no complete frames recorded")
    Track._next_id = 1
    trk = Tracker()
    tol = {"x": 1e-4, "y": 1e-4, "vx": 1e-4, "vy": 1e-4, "yaw": 1e-5, "yaw_rate": 1e-5}
    worst = {k: 0.0 for k in list(tol) + ["pos_cov", "vel_cov", "existence", "ttc"]}
    id_mismatch, field_fail, n_cmp, finite_ttc, min_ttc = 0, 0, 0, 0, math.inf
    first_fail = None
    diag = {k: 0.0 for k in ("pos_cov_abs", "vel_cov_abs", "pos_cov_entrywise", "vel_cov_entrywise")}
    for s in stamps:
        od = odos[s]
        qz, qw = od.pose.pose.orientation.z, od.pose.pose.orientation.w
        pose = (od.pose.pose.position.x, od.pose.pose.position.y, 2.0 * math.atan2(qz, qw))
        ego_v, ego_w = od.twist.twist.linear.x, od.twist.twist.angular.z
        dets = [det_to_world(o, pose) for o in objs[s].objects if o.score >= args.min_score]
        tracks = trk.step(s * 1e-9, dets)
        exp = {e["id"]: e for e in (track_to_base(tr, pose, ego_v, ego_w) for tr in tracks
                                    if tr.confirmed and tr.misses <= args.output_max_misses)}
        got = {o.track_id: o for o in trks[s].objects}
        if set(exp) != set(got):
            id_mismatch += 1
            first_fail = first_fail or f"t={s} ids python {sorted(exp)} vs node {sorted(got)}"
            continue
        for i, e in exp.items():
            g = got[i]
            n_cmp += 1
            vals = {"x": g.position.x, "y": g.position.y, "vx": g.velocity.x, "vy": g.velocity.y,
                    "yaw": g.yaw, "yaw_rate": g.yaw_rate}
            bad = g.classification != e["cls"] or g.confirmed != e["confirmed"] or g.age != e["age"]
            for k, tv in tol.items():
                d = abs(vals[k] - e[k]) if k != "yaw" else abs(wrap(vals[k] - e[k]))
                worst[k] = max(worst[k], d)
                bad |= d > tv
            for k, gv in (("pos_cov", g.position_covariance), ("vel_cov", g.velocity_covariance)):
                # relative to the matrix scale: entry-wise relative error is ill-defined for off-diagonal
                # entries that are rounding noise around zero (rotated isotropic covariances)
                diff = np.abs(np.asarray(gv, float) - e[k])
                scale = max(float(np.max(np.abs(e[k]))), 1e-6)
                d = float(np.max(diff)) / scale
                worst[k] = max(worst[k], d)
                diag[k + "_abs"] = max(diag[k + "_abs"], float(np.max(diff)))
                diag[k + "_entrywise"] = max(diag[k + "_entrywise"], float(np.max(diff / np.maximum(np.abs(e[k]), 1e-6))))
                bad |= d > 1e-5
            d = abs(g.existence_probability - e["existence"]) / max(e["existence"], 1e-6)
            worst["existence"] = max(worst["existence"], d)
            bad |= d > 1e-5
            if math.isinf(e["ttc"]) or math.isinf(g.time_to_collision):
                bad |= not (math.isinf(e["ttc"]) and math.isinf(g.time_to_collision))
            else:
                d = abs(g.time_to_collision - e["ttc"])
                worst["ttc"] = max(worst["ttc"], d)
                bad |= d > 1e-4 * max(1.0, e["ttc"])
                finite_ttc += 1
                min_ttc = min(min_ttc, e["ttc"])
            if bad:
                field_fail += 1
                first_fail = first_fail or f"t={s} track {i}"
    ok = id_mismatch == 0 and field_fail == 0
    res = {"frames": len(stamps), "track_outputs_compared": n_cmp, "frames_with_id_mismatch": id_mismatch,
           "tracks_with_field_mismatch": field_fail, "worst": worst, "covariance_diagnostics": diag, "finite_ttc_outputs": finite_ttc,
           "min_ttc_s": None if math.isinf(min_ttc) else min_ttc, "first_failure": first_fail, "pass": ok}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"frames {len(stamps)}, track outputs compared {n_cmp}, frames with ID mismatch {id_mismatch}, "
          f"tracks with field mismatch {field_fail}")
    print("worst: " + ", ".join(f"{k} {v:.2e}" for k, v in worst.items()))
    print("covariance diagnostics: " + ", ".join(f"{k} {v:.2e}" for k, v in diag.items()))
    print(f"finite TTC outputs {finite_ttc}, min TTC {res['min_ttc_s']}")
    if first_fail:
        print("first failure:", first_fail)
    print("TRACKER REPLAY CHECK:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
