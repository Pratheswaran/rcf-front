"""Record /perception/detections from the C++ fusion_trt node during a replay and check them against the
Python pipeline (Week 9: end-to-end C++ perception vs Python).

For every image the node published, the Python reference runs the same engine with the Python runtime
(tools/export/verify_trt.py TrtRunner) on inputs built in Python: Pillow decode + BILINEAR resize of the
JPEG from the recording, intrinsics from camera_info, camera mounting from /tf, and radar either
  A  the node's own /radar/front/features (recorded here)  -> isolates fusion_trt (C++ preprocessing,
     runtime, decoder); differences only from engine non-determinism
  B  the Python training recipe with the dataset's map poses (rcf.data.radar_features) -> adds the
     radar_preproc odometry difference: the whole C++ chain vs Python
Detections with score >= 0.3 are matched one-to-one (same class, centre distance); reported: unmatched
detections at 5 cm and at 0.5 m, and the centre distance of matched pairs. The typed output
/perception/objects (rcf_msgs/DetectedObjectArray) must carry the same objects as the markers, with the
covariance of the conformal radius of each object's class and range bin (config/uncertainty.yaml).
Fallback paths (Step 76, ADR-0025): every frame is checked with the engine the node says it used
(/perception/objects model field: fusion, radar-only, camera-only, none); --radar-engine / --camera-engine.

Example (inside the dev container, --gpus all; normally started by run_fusion_replay.sh):
    python tools/replay/check_fusion_trt.py --bag outputs/mcap/scene-0061
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.qos import QoSProfile
from rosbags.highlevel import AnyReader
from sensor_msgs.msg import PointCloud2
from visualization_msgs.msg import MarkerArray

try:
    from rcf_msgs.msg import DetectedObjectArray
except ImportError:          # workspace not sourced: skip the typed-output check
    DetectedObjectArray = None

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "perception"))
sys.path.insert(0, str(ROOT / "tools/replay"))
sys.path.insert(0, str(ROOT / "tools/export"))
from check_radar_features import load_bag  # noqa: E402
from check_radar_preproc import cloud_array, stamp_us, tf_matrix  # noqa: E402
from rcf.data.radar_features import COLUMNS, build_radar_features, select_causal  # noqa: E402

CLASSES = ("car", "truck_bus", "pedestrian", "cyclist")
W, H, MAX_POINTS, SCORE = 800, 448, 1024, 0.3


def match(a, b, tol):
    """a, b: (N, 3) x y label. Greedy one-to-one, same label, distance <= tol -> (unmatched count, distances)."""
    used = np.zeros(len(b), bool)
    un, dist = 0, []
    for p in a:
        best, bd = -1, tol
        for j, q in enumerate(b):
            if not used[j] and q[2] == p[2]:
                d = float(np.hypot(*(q[:2] - p[:2])))
                if d <= bd:
                    best, bd = j, d
        if best < 0:
            un += 1
        else:
            used[best] = True
            dist.append(bd)
    return un + int((~used).sum()), dist


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bag", default="outputs/mcap/scene-0061")
    ap.add_argument("--engine", default="checkpoints/engines/rcf_fusion_v0.2_fp16conv.plan")
    ap.add_argument("--radar-engine", default=None)
    ap.add_argument("--camera-engine", default=None)
    ap.add_argument("--idle", type=float, default=4.0)
    ap.add_argument("--timeout", type=float, default=240.0)
    ap.add_argument("--out", default="outputs/replay")
    args = ap.parse_args()
    bag = Path(args.bag)

    rclpy.init()
    node = rclpy.create_node("fusion_trt_check")
    dets, feats, objs, models, last = {}, {}, {}, {}, [None]

    def on_dets(msg):
        rows = []
        stamp = None
        for m in msg.markers:
            stamp = stamp_us(m.header.stamp)
            if m.action != 0:   # DELETEALL
                continue
            rows.append([m.pose.position.x, m.pose.position.y, CLASSES.index(m.ns)])
        if stamp is not None:
            dets[stamp] = np.array(rows, float).reshape(-1, 3)
        last[0] = time.monotonic()

    def on_feats(msg):
        feats[stamp_us(msg.header.stamp)] = cloud_array(msg, list(COLUMNS)) if msg.width else np.zeros((0, 8))

    def on_objs(msg):
        models[stamp_us(msg.header.stamp)] = int(msg.model)
        objs[stamp_us(msg.header.stamp)] = [(o.position.x, o.position.y, o.classification,
                                              o.position_covariance[0], o.velocity_covariance[0]) for o in msg.objects]

    node.create_subscription(MarkerArray, "/perception/detections", on_dets, QoSProfile(depth=100))
    if DetectedObjectArray is not None:
        node.create_subscription(DetectedObjectArray, "/perception/objects", on_objs, QoSProfile(depth=100))
    node.create_subscription(PointCloud2, "/radar/front/features", on_feats, QoSProfile(depth=100))
    print("check_fusion_trt: listening on /perception/detections ...", flush=True)
    start, max_pub = time.monotonic(), 0
    while time.monotonic() - start < args.timeout:
        rclpy.spin_once(node, timeout_sec=0.1)
        max_pub = max(max_pub, node.count_publishers("/perception/detections"))
        if last[0] and time.monotonic() - last[0] > args.idle:
            break
    node.destroy_node()
    rclpy.shutdown()
    if not dets:
        raise SystemExit("no detections received")

    import torch  # noqa: E402  (after the ROS part: keeps the listener light)
    from PIL import Image  # noqa: E402
    from rcf.models.bev import BevGrid  # noqa: E402
    from rcf.models.centerpoint_head import decode  # noqa: E402
    from verify_trt import TrtRunner  # noqa: E402

    # typed output: same objects as the markers, covariance from the conformal table
    import yaml  # noqa: E402
    params = yaml.safe_load((ROOT / "ros2_ws/src/rcf_fusion_trt/config/uncertainty.yaml").read_text())["fusion_trt"]["ros__parameters"]
    bins = params["range_bins"]

    def expected_var(kind, label, rng):
        b = 0
        while b + 2 < len(bins) and rng >= bins[b + 1]:
            b += 1
        return (params[f"{kind}_r90_{CLASSES[int(label)]}"][b] / 2.1459660262893472) ** 2

    typed = {"frames": len(objs), "object_mismatch": 0, "cov_max_rel_err": 0.0}
    for t, ol in objs.items():
        md = dets.get(t, np.zeros((0, 3)))
        if len(ol) != len(md) or (len(ol) and np.abs(np.array([o[:3] for o in ol]) - md).max() > 1e-4):
            typed["object_mismatch"] += 1
        for x, y, lab, pv, vv in ol:
            r = float(np.hypot(x, y))
            for got, kind in ((pv, "position"), (vv, "velocity")):
                e = expected_var(kind, lab, r)
                typed["cov_max_rel_err"] = max(typed["cov_max_rel_err"], abs(got - e) / e)

    sweeps, world_from_ego, cams = load_bag(bag)
    ts = [s.timestamp_us for s in sweeps]
    jpeg, K, cam_mount = {}, {}, {}
    with AnyReader([bag]) as reader:
        conns = [c for c in reader.connections if c.topic in ("/camera/front/image/compressed", "/camera/front/camera_info", "/tf")]
        for conn, _, raw in reader.messages(connections=conns):
            m = reader.deserialize(raw, conn.msgtype)
            if conn.topic == "/tf":
                for tr in m.transforms:
                    if tr.child_frame_id == "cam_front":
                        cam_mount[stamp_us(tr.header.stamp)] = tf_matrix(tr)
            elif conn.topic == "/camera/front/camera_info":
                K[stamp_us(m.header.stamp)] = (np.array(m.k, np.float64).reshape(3, 3), m.width, m.height)
            elif stamp_us(m.header.stamp) in dets:
                jpeg[stamp_us(m.header.stamp)] = bytes(m.data)

    grid = BevGrid()
    runners = {0: TrtRunner(Path(args.engine))}
    if args.radar_engine:
        runners[1] = TrtRunner(Path(args.radar_engine))
    if args.camera_engine:
        runners[2] = TrtRunner(Path(args.camera_engine))

    def run(img, Ks, mount, radar, model=0):
        runner = runners[model]
        pts = np.zeros((1, MAX_POINTS, 8), np.float32)
        mask = np.zeros((1, MAX_POINTS), np.float32)
        k = min(len(radar), MAX_POINTS)
        pts[0, :k], mask[0, :k] = radar[:k], 1.0
        inp = {"image": torch.from_numpy(img)[None], "K": torch.from_numpy(Ks)[None],
               "ego_from_cam": torch.from_numpy(mount.astype(np.float32))[None],
               "points": torch.from_numpy(pts), "point_mask": torch.from_numpy(mask)}
        runner.set_inputs({k: v for k, v in inp.items() if k in runner.bufs})
        runner.run()
        d = np.asarray(decode(runner.bufs["heatmap"].float().cpu(), runner.bufs["regression"].float().cpu(), grid)[0])
        d = d[d[:, 9] >= SCORE] if len(d) else d.reshape(0, 11)
        return np.column_stack([d[:, 0], d[:, 1], d[:, 10]]) if len(d) else np.zeros((0, 3))

    res = {"A_node_radar": {"un5cm": 0, "un50cm": 0, "dist": [], "ref_dets": 0},
           "B_python_radar": {"un5cm": 0, "un50cm": 0, "dist": [], "ref_dets": 0}}
    frames = node_dets = scan_only = 0
    dummy_img, dummy_K, dummy_mount = np.zeros((3, H, W), np.float32), np.eye(3, dtype=np.float32), np.eye(4)
    per_model = {0: 0, 1: 0, 2: 0, 3: 0}
    none_with_dets = 0
    for t, nd in sorted(dets.items()):
        if models.get(t, 0) == 1 and t not in jpeg and t in feats:   # camera down: radar-only on a scan-time cloud
            per_model[1] += 1
            scan_only += 1
            frames += 1
            node_dets += len(nd)
            ref = run(dummy_img, dummy_K, dummy_mount, feats[t], 1)
            u5, dist = match(nd, ref, 0.05)
            u50, dist50 = match(nd, ref, 0.5)
            r = res["A_node_radar"]
            r["un5cm"] += u5
            r["un50cm"] += u50
            r["dist"] += dist50
            r["ref_dets"] += len(ref)
            continue
        if t not in jpeg or t not in K or t not in cam_mount or t not in world_from_ego:
            continue
        Kraw, w, h = K[t]
        img = Image.open(io.BytesIO(jpeg[t])).convert("RGB")
        chw = np.ascontiguousarray(np.asarray(img.resize((W, H), Image.BILINEAR)).transpose(2, 0, 1)).astype(np.float32)
        Ks = Kraw.copy()
        Ks[0] *= W / img.width
        Ks[1] *= H / img.height
        Ks = Ks.astype(np.float32)
        model = models.get(t, 0)
        per_model[model] += 1
        if model == 3:                      # both sensors lost: the node must publish nothing
            none_with_dets += int(len(nd) > 0)
            continue
        radars = {}
        if model == 2:                      # camera-only engine: radar not used
            radars["A_node_radar"] = np.zeros((0, 8), np.float32)
        else:
            if t in feats:
                radars["A_node_radar"] = feats[t]
            sel = [i for i in select_causal(ts, t, 5) if (t - ts[i]) * 1e-6 <= 0.5]
            sel = [i for k, i in enumerate(sel) if i == sel[0] + k]
            radars["B_python_radar"] = build_radar_features([sweeps[i] for i in sel], world_from_ego[t], t)
        frames += 1
        node_dets += len(nd)
        for name, radar in radars.items():
            ref = run(chw, Ks, cam_mount[t], radar, model)
            u5, dist = match(nd, ref, 0.05)
            u50, dist50 = match(nd, ref, 0.5)
            r = res[name]
            r["un5cm"] += u5
            r["un50cm"] += u50
            r["dist"] += dist50
            r["ref_dets"] += len(ref)

    print(f"\nC++ fusion_trt node vs Python pipeline (same engine) on {frames} images, {node_dets} node detections "
          f"(score >= {SCORE}); publishers {max_pub}")
    print(f"  perception path per frame (node): fusion {per_model[0]}, radar-only {per_model[1]}, camera-only "
          f"{per_model[2]}, none {per_model[3]} ({none_with_dets} 'none' frames with detections; {scan_only} radar-only "
          f"frames without an image)")
    print(f"  typed /perception/objects: {typed['frames']} frames, {typed['object_mismatch']} differ from the markers, "
          f"covariance max relative error {typed['cov_max_rel_err']:.1e} vs the conformal table")
    out_res = {"bag": str(bag), "frames": frames, "node_detections": node_dets, "publishers": max_pub,
               "typed_output": typed, "frames_per_model": {["fusion", "radar", "camera", "none"][k]: v for k, v in per_model.items()},
               "none_frames_with_detections": none_with_dets, "radar_frames_without_image": scan_only, "comparisons": {}}
    for name, r in res.items():
        d = np.asarray(r["dist"])
        summ = {"reference_detections": r["ref_dets"], "unmatched_at_5cm": r["un5cm"], "unmatched_at_0.5m": r["un50cm"],
                "matched_distance_m": {"median": float(np.median(d)), "p95": float(np.percentile(d, 95)),
                                       "max": float(d.max())} if len(d) else {}}
        out_res["comparisons"][name] = summ
        md = summ["matched_distance_m"]
        print(f"  {name:<15} reference {r['ref_dets']:>5} detections; unmatched {r['un5cm']:>4} at 5 cm, {r['un50cm']:>4} at 0.5 m; "
              f"matched distance median {md.get('median', float('nan')):.3f} m, p95 {md.get('p95', float('nan')):.3f} m")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"fusion_trt_{bag.name}.json").write_text(json.dumps(out_res, indent=2))
    print(f"Saved {out}/fusion_trt_{bag.name}.json")


if __name__ == "__main__":
    main()
