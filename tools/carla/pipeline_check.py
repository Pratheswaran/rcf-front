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


def overlay(jpegs, gt, dets, out="outputs/carla/pipeline_overlay.png"):
    """Ground-truth centres (grey) and detections (blue) drawn into camera frames with the pipeline's camera
    model: K from the 64.56 deg FOV, camera at (1.701, 0.016, 1.511) m in base_link (ADR-0016)."""
    import io
    from PIL import Image, ImageDraw
    fx = 800.0 / math.tan(math.radians(64.56) / 2)
    frames = [st for st in sorted(jpegs) if st in gt and dets.get(st)][:6]
    if not frames:
        return
    tiles = []
    for st in frames:
        img = Image.open(io.BytesIO(jpegs[st])).convert("RGB")
        d = ImageDraw.Draw(img)
        def proj(x, y, z):
            xc, yc, zc = x - CAM_X, y - 0.016, z - 1.511
            return (800 - fx * yc / xc, 450 - fx * zc / xc) if xc > 1.0 else None
        for g in gt[st]:
            p = proj(*g)
            if p:
                d.ellipse([p[0] - 12, p[1] - 12, p[0] + 12, p[1] + 12], outline=(160, 160, 160), width=5)
                d.text((p[0] + 14, p[1] - 8), f"{math.hypot(g[0] - CAM_X, g[1]):.0f} m", fill=(255, 255, 255))
        for o in dets[st]:
            p = proj(o[0], o[1], o[4])
            if p:
                d.line([p[0] - 12, p[1] - 12, p[0] + 12, p[1] + 12], fill=(42, 111, 219), width=5)
                d.line([p[0] - 12, p[1] + 12, p[0] + 12, p[1] - 12], fill=(42, 111, 219), width=5)
        tiles.append(img.resize((800, 450)))
    W = Image.new("RGB", (1600, 450 * ((len(tiles) + 1) // 2)), (255, 255, 255))
    for i, t in enumerate(tiles):
        W.paste(t, ((i % 2) * 800, (i // 2) * 450))
    W.save(out)


def main():
    rclpy.init()
    node = rclpy.create_node("pipeline_check")
    stamps = defaultdict(list)
    img_arrival, latency, dets, gt, feats, jpegs = {}, [], {}, {}, {}, {}

    def track(topic):
        def cb(m):
            stamps[topic].append(ns(m.header.stamp))
            if topic == "/camera/front/image/compressed":
                img_arrival[ns(m.header.stamp)] = time.monotonic()
                if len(stamps[topic]) % 50 == 25:          # keep a few frames for the overlay figure
                    jpegs[ns(m.header.stamp)] = bytes(m.data)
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
        dets[st] = [(o.position.x, o.position.y, int(o.classification), float(o.score), o.position.z)
                    for o in m.objects]

    def on_feats(m):
        n = m.width * m.height
        if n:
            a = np.frombuffer(bytes(m.data), np.float32).reshape(n, m.point_step // 4)
            # radar_preproc stamps features with the camera time rounded to microseconds: key by millisecond
            feats[round(ns(m.header.stamp) / 1e6)] = a[:, :2].copy()   # x, y in base_link at camera time

    def on_gt(m):
        gt[ns(m.header.stamp)] = [(p.position.x, p.position.y, p.position.z) for p in m.poses]

    node.create_subscription(DetectedObjectArray, "/perception/objects", on_objects, QoSProfile(depth=50))
    node.create_subscription(PoseArray, "/sim/gt_vehicles", on_gt, QoSProfile(depth=200))
    node.create_subscription(PointCloud2, "/radar/front/features", on_feats, qos_profile_sensor_data)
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
    img = sorted(set(stamps["/camera/front/image/compressed"]))
    if len(img) > 1:
        g = np.diff(img) * 1e-9
        res["camera_gaps"] = {"max_gap_s": round(float(g.max()), 3),
                              "gaps_over_0p15s_one_or_more_lost": int((g > 0.15).sum()),
                              "gaps_over_0p25s_monitor_watchdog": int((g > 0.25).sum())}
    n_img = res["messages"].get("/camera/front/image/compressed", 0)
    res["frames_with_detections_output_pct"] = round(100 * len(dets) / n_img, 1) if n_img else None
    if latency:
        res["image_to_objects_latency_ms_p50_p95_max"] = [round(float(np.percentile(latency, q)), 1) for q in (50, 95)] \
            + [round(max(latency), 1)]
    tp = fn = fp = 0
    errs, dxy, pts_gt, pts_tp, pts_fp = [], [], [], [], []
    for st, D in dets.items():
        if st not in gt:
            continue
        G = [g[:2] for g in gt[st] if in_zone(g[0], g[1])]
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
                dxy.append((Dz[best][0] - g[0], Dz[best][1] - g[1], math.hypot(g[0] - CAM_X, g[1])))
        for j, d in enumerate(Dz):
            if j not in used:
                fp += 1; pts_fp.append(d[:2])
    res["vehicles_front_zone"] = {
        "frames_scored": sum(1 for st in dets if st in gt), "gt_instances": tp + fn, "tp": tp, "fn": fn, "fp": fp,
        "recall": round(tp / (tp + fn), 3) if tp + fn else None,
        "precision": round(tp / (tp + fp), 3) if tp + fp else None,
        "position_error_m_p50_p90": [round(float(np.percentile(errs, q)), 2) for q in (50, 90)] if errs else None,
        "position_bias_m_median_forward_lateral": [round(float(np.median([d[0] for d in dxy])), 2),
                                                   round(float(np.median([d[1] for d in dxy])), 2)] if dxy else None,
        "forward_bias_m_by_range_0_20_20_35_35_50": [round(float(np.median([d[0] for d in dxy if lo <= d[2] < hi])), 2)
                                                     if any(lo <= d[2] < hi for d in dxy) else None
                                                     for lo, hi in ((0, 20), (20, 35), (35, 50))],
        "match_radius_m": MATCH_M, "note": "classes car + truck/bus; gt = CARLA box centres; simulation images"}
    gt_ms = {round(st / 1e6): G for st, G in gt.items()}   # ms keys (see on_feats)
    rdx = []
    for st, G in gt_ms.items():
        F = feats.get(st)
        if F is None:
            continue
        for g in G:
            g = g[:2]
            if not in_zone(*g):
                continue
            sel = (np.abs(F[:, 1] - g[1]) < 1.2) & (F[:, 0] - g[0] > -5.0) & (F[:, 0] - g[0] < 3.0)
            if sel.any():
                rdx.append(float(np.min(F[sel, 0] - g[0])))   # nearest radar return of this car
    gt_ms = {round(st / 1e6): G for st, G in gt.items()}
    both = [st for st in gt_ms if st in feats]
    near = []
    for st in both[:200]:
        for g in gt_ms[st]:
            g = g[:2]
            if in_zone(*g):
                d = np.hypot(feats[st][:, 0] - g[0], feats[st][:, 1] - g[1])
                near.append(float(d.min()))
    res["radar_match_debug"] = {"feature_frames": len(feats), "gt_frames": len(gt), "common_stamps": len(both),
                                "nearest_feature_to_gt_m_p10_p50": [round(float(np.percentile(near, q)), 2)
                                                                    for q in (10, 50)] if near else None}
    res["radar_nearest_return_minus_gt_centre_m"] = {
        "cars": len(rdx), "median": round(float(np.median(rdx)), 2) if rdx else None,
        "p10_p90": [round(float(np.percentile(rdx, q)), 2) for q in (10, 90)] if rdx else None}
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
    overlay(jpegs, gt, dets)
    node.destroy_node(); rclpy.try_shutdown()


if __name__ == "__main__":
    main()
