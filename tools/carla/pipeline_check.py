#!/usr/bin/env python3
"""Live check of the production pipeline on CARLA: topic rates, adapter-to-detection latency, and
detections vs ground-truth vehicles (/sim/gt_vehicles) in the front zone. Stops on SIGINT/SIGTERM and
writes outputs/carla/pipeline_check.{json,png}."""
import json
import math
import pathlib
import time
from collections import defaultdict

import numpy as np
import rclpy
from geometry_msgs.msg import PoseArray, TwistWithCovarianceStamped
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, PointCloud2

from rcf_msgs.msg import DetectedObjectArray

CAM_X = 1.701
ZONE_M, ZONE_DEG, MATCH_M = 50.0, 32.0, 2.0


def ns(st):
    return st.sec * 1_000_000_000 + st.nanosec


def in_zone(x, y):
    dx = x - CAM_X
    return dx > 1.0 and math.hypot(dx, y) < ZONE_M and abs(math.degrees(math.atan2(y, dx))) < ZONE_DEG


def main():
    rclpy.init()
    node = rclpy.create_node("pipeline_check")
    stamps = defaultdict(list)
    img_arrival, latency, dets, gt = {}, [], {}, {}

    def track(topic):
        def cb(m):
            stamps[topic].append(ns(m.header.stamp))
            if topic == "/camera/front/image/compressed":
                img_arrival[ns(m.header.stamp)] = time.monotonic()
        return cb

    for topic, typ in (("/camera/front/image/compressed", CompressedImage), ("/camera/front/camera_info", CameraInfo),
                       ("/radar/front/points", PointCloud2), ("/radar/front/features", PointCloud2),
                       ("/ego/twist", TwistWithCovarianceStamped)):
        node.create_subscription(typ, topic, track(topic), qos_profile_sensor_data)

    def on_objects(m):
        st = ns(m.header.stamp)
        stamps["/perception/objects"].append(st)
        if st in img_arrival:
            latency.append(1000 * (time.monotonic() - img_arrival[st]))
        dets[st] = [(o.position.x, o.position.y, int(o.classification), float(o.score)) for o in m.objects]

    def on_gt(m):
        gt[ns(m.header.stamp)] = [(p.position.x, p.position.y) for p in m.poses]

    node.create_subscription(DetectedObjectArray, "/perception/objects", on_objects, QoSProfile(depth=50))
    node.create_subscription(PoseArray, "/sim/gt_vehicles", on_gt, QoSProfile(depth=200))
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.2)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass

    res = {"rates_hz_sim_time": {}, "messages": {}}
    for topic, v in sorted(stamps.items()):
        v = sorted(set(v))
        res["messages"][topic] = len(v)
        res["rates_hz_sim_time"][topic] = round((len(v) - 1) / ((v[-1] - v[0]) * 1e-9), 2) if len(v) > 1 else None
    n_img = res["messages"].get("/camera/front/image/compressed", 0)
    res["frames_with_detections_output_pct"] = round(100 * len(dets) / n_img, 1) if n_img else None
    if latency:
        res["image_to_objects_latency_ms_p50_p95_max"] = [round(float(np.percentile(latency, q)), 1) for q in (50, 95)] \
            + [round(max(latency), 1)]
    tp = fn = fp = 0
    errs, pts_gt, pts_tp, pts_fp = [], [], [], []
    for st, D in dets.items():
        if st not in gt:
            continue
        G = [g for g in gt[st] if in_zone(*g)]
        Dz = [d for d in D if in_zone(d[0], d[1]) and d[2] in (0, 1)]   # car, truck/bus
        used = set()
        for g in G:
            pts_gt.append(g)
            best, bd = None, MATCH_M
            for j, d in enumerate(Dz):
                dd = math.hypot(d[0] - g[0], d[1] - g[1])
                if j not in used and dd < bd:
                    best, bd = j, dd
            if best is None:
                fn += 1
            else:
                used.add(best); tp += 1; errs.append(bd); pts_tp.append(Dz[best][:2])
        for j, d in enumerate(Dz):
            if j not in used:
                fp += 1; pts_fp.append(d[:2])
    res["vehicles_front_zone"] = {
        "frames_scored": sum(1 for st in dets if st in gt), "gt_instances": tp + fn, "tp": tp, "fn": fn, "fp": fp,
        "recall": round(tp / (tp + fn), 3) if tp + fn else None,
        "precision": round(tp / (tp + fp), 3) if tp + fp else None,
        "position_error_m_p50_p90": [round(float(np.percentile(errs, q)), 2) for q in (50, 90)] if errs else None,
        "match_radius_m": MATCH_M, "note": "classes car + truck/bus; gt = CARLA box centres; simulation images"}
    out = pathlib.Path("outputs/carla/pipeline_check.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 7))
    for P, col, lab, mk in ((pts_gt, "#999", "ground-truth vehicle", "o"), (pts_tp, "#2a6fdb", "detection (matched)", "x"),
                            (pts_fp, "#c0392b", "detection (false positive)", "x")):
        if P:
            P = np.array(P)
            ax.scatter(-P[:, 1], P[:, 0], s=10 if mk == "o" else 14, c=col, marker=mk, alpha=0.5, label=lab)
    for side in (-1, 1):
        a = math.radians(ZONE_DEG)
        ax.plot([0, side * ZONE_M * math.sin(a)], [CAM_X, CAM_X + ZONE_M * math.cos(a)], color="#ccc", lw=1)
    ax.set(xlabel="lateral (m, right +)", ylabel="forward (m)", aspect="equal",
           title=f"CARLA closed loop: recall {res['vehicles_front_zone']['recall']}, "
                 f"precision {res['vehicles_front_zone']['precision']}")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(out.with_suffix(".png"), dpi=140)
    node.destroy_node(); rclpy.try_shutdown()


if __name__ == "__main__":
    main()
