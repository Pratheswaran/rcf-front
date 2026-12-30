"""Record /safety/health from the C++ safety_monitor node during a replay and check it against Python.

The reference is the Python monitor (perception/rcf/monitor) on inputs it builds itself: the JPEG of every
camera frame read from the recording, decoded with Pillow and resized to 800x448 with Image.BILINEAR (the
image fusion_trt sees), plus the point count of the radar features the node was paired with. Checked per
frame: the six camera metrics (relative error), camera_lost / radar_lost / reasons / frame mode, and the
debounced active mode from the Python state machine run over the same frames in order. Also reported: how
often the monitor left NOMINAL on this drive (false alarms if the drive is clean), why, the processing time,
and a figure of the metrics against their thresholds.

Example (inside the dev container, ROS sourced; normally started by run_monitor_replay.sh):
    python tools/replay/check_monitor.py --bag outputs/mcap/scene-0061
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import rclpy
from PIL import Image
from rclpy.qos import QoSProfile
from rosbags.highlevel import AnyReader

from rcf_msgs.msg import SensorHealth

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "perception"))
from rcf.monitor import ModeStateMachine, assess, load_thresholds  # noqa: E402

W, H = 800, 448
MODES = ("NOMINAL", "DEGRADED", "FALLBACK_RADAR", "FALLBACK_CAMERA", "UNAVAILABLE")
REASONS = {1: "cam_featureless", 2: "cam_dark", 4: "cam_saturated", 8: "cam_blur"}
METRICS = {"std": "cam_std", "mean": "cam_mean", "dark_frac": "cam_dark_frac",
           "saturated_frac": "cam_saturated_frac", "featureless_frac": "cam_featureless_frac",
           "sharpness": "cam_sharpness"}


def stamp_ns(st) -> int:
    return int(st.sec) * 1_000_000_000 + int(st.nanosec)


def load_jpegs(bag: Path) -> dict:
    out = {}
    with AnyReader([bag]) as reader:
        conns = [c for c in reader.connections if c.topic == "/camera/front/image/compressed"]
        for conn, _, raw in reader.messages(connections=conns):
            m = reader.deserialize(raw, conn.msgtype)
            out[stamp_ns(m.header.stamp)] = bytes(m.data)
    return out


def reference_image(jpeg: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(jpeg)).convert("RGB").resize((W, H), Image.BILINEAR)
    return np.ascontiguousarray(np.asarray(img).transpose(2, 0, 1))


def plot(rows, thr, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.array([r["t"] for r in rows])
    fig, ax = plt.subplots(4, 1, figsize=(10, 8), sharex=True, gridspec_kw={"height_ratios": [2, 2, 2, 1]})
    panels = [("sharpness", "cam_sharpness", "blur if below", "Sharpness (Laplacian var.)"),
              ("featureless_frac", "cam_featureless_frac", "featureless if above", "Textureless tiles (share)"),
              ("dark_frac", "cam_dark_frac", "dark if above", "Dark / saturated blocks (share)")]
    for a, (key, tkey, lab, ylab) in zip(ax[:3], panels):
        a.plot(t, [r["node"][key] for r in rows], color="#2a6fdb", lw=2, label=key.replace("_", " "))
        a.axhline(getattr(thr, tkey), color="#555", ls="--", lw=1, label=f"threshold ({lab})")
        if key == "dark_frac":
            a.plot(t, [r["node"]["saturated_frac"] for r in rows], color="#d9822b", lw=2, label="saturated frac")
            a.axhline(thr.cam_saturated_frac, color="#d9822b", ls=":", lw=1, label="threshold saturated")
        a.set_ylabel(ylab, fontsize=9)
        a.legend(loc="upper right", fontsize=8, frameon=False)
        a.grid(alpha=0.25)
    colors = {"NOMINAL": "#3a9a5b", "DEGRADED": "#e3b23c", "FALLBACK_RADAR": "#d9822b",
              "FALLBACK_CAMERA": "#8e5bb5", "UNAVAILABLE": "#c0392b"}
    dt = np.median(np.diff(t)) if len(t) > 1 else 0.1
    for r in rows:
        ax[3].axvspan(r["t"], r["t"] + dt, color=colors[r["node_mode"]], lw=0)
    ax[3].set_yticks([])
    ax[3].set_ylabel("Active mode", fontsize=9)
    ax[3].set_xlabel("time in drive [s]")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    ax[3].legend(handles, list(colors), ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.6), frameon=False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bag", default="outputs/mcap/scene-0061")
    ap.add_argument("--tol", type=float, default=1e-9, help="relative tolerance on the camera metrics")
    ap.add_argument("--idle", type=float, default=5.0)
    ap.add_argument("--timeout", type=float, default=240.0)
    ap.add_argument("--out", default="outputs/replay/monitor_check.json")
    args = ap.parse_args()
    thr = load_thresholds()

    rclpy.init()
    node = rclpy.create_node("check_monitor")
    frames, watchdog, last = {}, [], [0.0]

    def on_health(m):
        if m.source == SensorHealth.SOURCE_FRAME:
            frames[stamp_ns(m.header.stamp)] = m
            last[0] = time.monotonic()
        else:
            watchdog.append(time.monotonic())

    node.create_subscription(SensorHealth, "/safety/health", on_health, QoSProfile(depth=200))
    t_start = time.monotonic()
    while time.monotonic() - t_start < args.timeout:
        rclpy.spin_once(node, timeout_sec=0.1)
        if last[0] and time.monotonic() - last[0] > args.idle:
            break
    node.destroy_node()
    rclpy.shutdown()

    # watchdog steps after the last frame are the end of the recording; only those in between count
    watchdog = [w for w in watchdog if w < last[0]]
    jpegs = load_jpegs(Path(args.bag))
    stamps = sorted(frames)
    print(f"recorded: {len(frames)} health messages for {len(jpegs)} camera frames in the recording; "
          f"{len(watchdog)} watchdog steps during the drive (camera gaps > camera_timeout_s)")
    if not stamps:
        sys.exit("no health messages recorded")
    missing = sorted(set(jpegs) - set(frames))
    sm = ModeStateMachine()
    worst = {k: 0.0 for k in METRICS}
    flag_fail = mode_fail = 0
    first_fail, rows = None, []
    t0 = stamps[0]
    for s in stamps:
        m = frames[s]
        if s not in jpegs:
            sys.exit(f"health message for stamp {s} has no camera frame in the recording")
        ref = assess({"image": reference_image(jpegs[s]), "radar": np.zeros((m.radar_points, 1))}, thr)
        ref_mode = sm.step(ref)
        node_vals = {k: float(getattr(m, f)) for k, f in METRICS.items()}
        for k in METRICS:
            r = ref["camera"][k]
            worst[k] = max(worst[k], abs(node_vals[k] - r) / max(1.0, abs(r)))
        node_reasons = sorted(v for b, v in REASONS.items() if m.reasons & b)
        flags_ok = (m.camera_lost == ref["camera_lost"] and m.radar_lost == ref["radar_lost"]
                    and node_reasons == sorted(ref["reasons"]) and MODES[m.frame_mode] == ref["mode"])
        mode_ok = MODES[m.mode] == ref_mode
        flag_fail += not flags_ok
        mode_fail += not mode_ok
        if (not flags_ok or not mode_ok) and first_fail is None:
            first_fail = (s, MODES[m.frame_mode], ref["mode"], MODES[m.mode], ref_mode, node_reasons, ref["reasons"])
        rows.append({"t": (s - t0) * 1e-9, "node": node_vals, "node_mode": MODES[m.mode],
                     "frame_mode": MODES[m.frame_mode], "reasons": node_reasons,
                     "radar_points": int(m.radar_points), "ms": float(m.processing_ms)})

    metric_ok = all(v <= args.tol for v in worst.values())
    active = Counter(r["node_mode"] for r in rows)
    per_frame = Counter(r["frame_mode"] for r in rows)
    reasons = Counter(x for r in rows for x in r["reasons"])
    ms = np.array([r["ms"] for r in rows])
    no_radar = sum(r["radar_points"] == 0 for r in rows)
    print(f"camera metrics, worst relative error (tol {args.tol:g}): "
          + ", ".join(f"{k} {v:.2e}" for k, v in worst.items()))
    print(f"per-frame flags (camera_lost, radar_lost, reasons, frame mode): {len(rows) - flag_fail}/{len(rows)} identical")
    print(f"active mode after debouncing: {len(rows) - mode_fail}/{len(rows)} identical")
    if first_fail:
        print(f"  first mismatch at stamp {first_fail[0]}: frame mode node {first_fail[1]} / python {first_fail[2]}, "
              f"active node {first_fail[3]} / python {first_fail[4]}, reasons node {first_fail[5]} / python {first_fail[6]}")
    if missing:
        print(f"camera frames without a health message: {len(missing)} (first {missing[0]})")
    print(f"frames by active mode: " + ", ".join(f"{k} {active.get(k, 0)}" for k in MODES))
    print(f"frames by single-frame mode: " + ", ".join(f"{k} {per_frame.get(k, 0)}" for k in MODES))
    print(f"degradation reasons (frames): {dict(reasons) or 'none'}; frames without radar features: {no_radar}")
    print(f"processing per frame (decode + resize + checks): median {np.median(ms):.2f} ms, p99 {np.percentile(ms, 99):.2f} ms, "
          f"max {ms.max():.2f} ms")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = out.with_suffix(".png")
    plot(rows, thr, fig, f"Safety monitor on {Path(args.bag).name}: camera health vs calibrated thresholds")
    status = metric_ok and flag_fail == 0 and mode_fail == 0 and not missing and not watchdog
    out.write_text(json.dumps({
        "bag": args.bag, "frames": len(rows), "missing": len(missing), "watchdog_steps": len(watchdog),
        "worst_rel_error": worst, "tol": args.tol, "flag_mismatches": flag_fail, "mode_mismatches": mode_fail,
        "active_modes": dict(active), "frame_modes": dict(per_frame), "reasons": dict(reasons),
        "frames_without_radar": no_radar, "ms_median": float(np.median(ms)), "ms_p99": float(np.percentile(ms, 99)),
        "pass": bool(status), "series": rows}, indent=1))
    print(f"figure: {fig}")
    print("PASS" if status else "FAIL")
    sys.exit(0 if status else 1)


if __name__ == "__main__":
    main()
