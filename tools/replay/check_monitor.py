"""Record /safety/health from the C++ safety_monitor node during a replay and check it against Python.

The reference is the Python monitor (perception/rcf/monitor) on inputs it builds itself: the JPEG of every
camera frame read from the recording, decoded with Pillow and resized to 800x448 with Image.BILINEAR (the
image fusion_trt sees), plus the point count of the radar features the node was paired with. Checked per
frame: the six camera metrics (relative error), camera_lost / radar_lost / reasons / frame mode, and the
debounced active mode from the Python state machine, fed the frames and the node's watchdog steps in the
order they arrived. Checks across frames are recomputed too: the frame-to-frame change (frozen image) from the
Python FrameChange over the same frame sequence (reset where the node's camera watchdog fired), and the radar
stream flag carried by each message is applied as in the node. Also reported: how often the monitor left NOMINAL, why, the processing time, and a
figure of the metrics against their thresholds.

With --fault <bag>.fault.json (a recording from inject_faults.py) it also measures, end to end on the
replay clock: detection latency = first health message with an active mode other than NOMINAL minus the
moment the first faulty sample was published (REQ_SYS_002: 300 ms), and recovery = first NOMINAL message
after the last faulty sample. Bag stamps are mapped to arrival time with the median transport offset of the
camera images, which the checker also receives.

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
from sensor_msgs.msg import CompressedImage

from rcf_msgs.msg import SensorHealth

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "perception"))
from rcf.monitor import FrameChange, ModeStateMachine, OddCheck, TemporalBlockage, assess, load_thresholds  # noqa: E402

W, H = 800, 448
REQ_LATENCY_MS = 300.0
MODES = ("NOMINAL", "DEGRADED", "FALLBACK_RADAR", "FALLBACK_CAMERA", "UNAVAILABLE")
COLORS = {"NOMINAL": "#3a9a5b", "DEGRADED": "#e3b23c", "FALLBACK_RADAR": "#d9822b",
          "FALLBACK_CAMERA": "#8e5bb5", "UNAVAILABLE": "#c0392b"}
REASONS = {1: "cam_featureless", 2: "cam_dark", 4: "cam_saturated", 8: "cam_blur", 16: "cam_blocked",
           32: "ego_inconsistent"}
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


def reference_image(jpeg: bytes, scale: int = 2) -> np.ndarray:
    img = Image.open(io.BytesIO(jpeg))
    if scale > 1:                              # libjpeg scaled decode, as the node's decode_scale (Step 75)
        img.draft("RGB", (img.width // scale, img.height // scale))
    img = img.convert("RGB").resize((W, H), Image.BILINEAR)
    return np.ascontiguousarray(np.asarray(img).transpose(2, 0, 1))


def plot(rows, bar, thr, path: Path, title: str, fault=None) -> None:
    """rows: frames (t, metrics); bar: every health event (t, active mode); fault: (t_on, t_off, t_detect)."""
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
    for (t_ev, mode), nxt in zip(bar, bar[1:] + [(bar[-1][0] + 0.083, None)]):
        ax[3].axvspan(t_ev, nxt[0], color=COLORS[mode], lw=0)      # each event lasts until the next one
    if fault:
        for a in ax[:3]:
            a.axvspan(fault[0], fault[1], color="#888", alpha=0.18, lw=0)
        ax[3].axvspan(fault[0], fault[1], ymin=0.78, ymax=1.0, color="#333", lw=0)   # fault-on strip
        if fault[2] is not None:
            for a in ax:
                a.axvline(fault[2], color="#c0392b", lw=1.2)
    ax[3].set_yticks([])
    ax[3].set_ylabel("Active mode", fontsize=9)
    ax[3].set_xlabel("time in drive [s]" + ("   (grey / black strip: fault on, red line: detected)" if fault else ""))
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS.values()]
    ax[3].legend(handles, list(COLORS), ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.6), frameon=False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bag", default="outputs/mcap/scene-0061")
    ap.add_argument("--fault", default=None, help="<bag>.fault.json written by inject_faults.py")
    ap.add_argument("--tol", type=float, default=1e-9, help="relative tolerance on the camera metrics")
    ap.add_argument("--decode-scale", type=int, default=2, help="must match the node parameter decode_scale")
    ap.add_argument("--startup", type=float, default=1.0, help="seconds after the first frame not counted as false alarms")
    ap.add_argument("--idle", type=float, default=5.0)
    ap.add_argument("--timeout", type=float, default=240.0)
    ap.add_argument("--out", default="outputs/replay/monitor_check.json")
    args = ap.parse_args()
    thr = load_thresholds()
    fault = json.loads(Path(args.fault).read_text()) if args.fault else None

    rclpy.init()
    node = rclpy.create_node("check_monitor")
    events, offsets, last = [], [], [0.0]     # events: (arrival, msg) in arrival order

    def on_health(m):
        events.append((time.monotonic(), m))
        if m.source == SensorHealth.SOURCE_FRAME:
            last[0] = time.monotonic()

    def on_image(m):
        offsets.append(time.monotonic() - stamp_ns(m.header.stamp) * 1e-9)

    node.create_subscription(SensorHealth, "/safety/health", on_health, QoSProfile(depth=200))
    node.create_subscription(CompressedImage, "/camera/front/image/compressed", on_image, QoSProfile(depth=50))
    t_start = time.monotonic()
    while time.monotonic() - t_start < args.timeout:
        rclpy.spin_once(node, timeout_sec=0.1)
        if last[0] and time.monotonic() - last[0] > args.idle:
            break
    node.destroy_node()
    rclpy.shutdown()

    events = [(a, m) for a, m in events if a <= last[0]]   # watchdog steps after the last frame = end of replay
    frames = {stamp_ns(m.header.stamp): (a, m) for a, m in events if m.source == SensorHealth.SOURCE_FRAME}
    n_watchdog = sum(m.source == SensorHealth.SOURCE_WATCHDOG for _, m in events)
    n_cam_wd = sum(m.source == SensorHealth.SOURCE_WATCHDOG and m.camera_stream_lost for _, m in events)
    off = float(np.median(offsets)) if offsets else 0.0          # arrival = stamp + off
    jpegs = load_jpegs(Path(args.bag))
    print(f"recorded: {len(frames)} health messages for {len(jpegs)} camera frames in the recording; "
          f"{n_watchdog} watchdog steps during the drive (camera {n_cam_wd}, radar {n_watchdog - n_cam_wd})")
    if not frames:
        sys.exit("no health messages recorded")
    missing = sorted(set(jpegs) - set(frames))
    t0 = min(frames)
    drive_t = lambda arrival: arrival - off - t0 * 1e-9          # noqa: E731  arrival -> seconds into the drive

    sm = ModeStateMachine()
    fc = FrameChange()
    tb = TemporalBlockage(thr)   # fed the speed the node used (published in ego_speed)
    odd = OddCheck(thr)          # REQ_SYS_016 speed limit, same speed; ego watchdog flag taken from the message
    n_unavail = 0
    n_frozen = n_blocked = 0
    worst = {k: 0.0 for k in METRICS}
    flag_fail = mode_fail = 0
    first_fail, rows, bar = None, [], []
    for arrival, m in events:
        if m.source == SensorHealth.SOURCE_WATCHDOG:
            # camera watchdog: camera lost, radar by its own stream; radar watchdog: radar lost, camera as before
            if m.camera_stream_lost:
                fc.reset()
                flag_fail += not (m.camera_lost and m.radar_lost == m.radar_stream_lost)
            elif m.radar_stream_lost:
                flag_fail += not m.radar_lost
            else:                                 # ego-motion watchdog (REQ_SYS_016)
                flag_fail += not m.ego_motion_lost
            ref_mode = sm.step({"camera_lost": m.camera_lost, "radar_lost": m.radar_lost, "mode": MODES[m.frame_mode]},
                               camera_stream_lost=m.camera_stream_lost, radar_stream_lost=m.radar_stream_lost,
                               unavailable=bool(m.ego_motion_lost or m.over_speed))
            mode_fail += MODES[m.mode] != ref_mode
            bar.append((drive_t(arrival), MODES[m.mode]))
            continue
        s = stamp_ns(m.header.stamp)
        if s not in jpegs:
            sys.exit(f"health message for stamp {s} has no camera frame in the recording")
        img = reference_image(jpegs[s], args.decode_scale)
        change = fc.update(img)
        frozen = change < thr.cam_frozen_change
        n_frozen += frozen
        blocked = tb.update(s * 1e-9, img, float(m.ego_speed))
        n_blocked += blocked
        share_ok = (np.isnan(tb.share) and np.isnan(m.cam_stuck_share)) or tb.share == m.cam_stuck_share
        ref = assess({"image": img, "radar": np.zeros((max(m.radar_points, 0), 1)), "frozen": frozen,
                      "radar_stream_lost": bool(m.radar_stream_lost), "blocked": blocked,
                      "ego_inconsistent": bool(m.ego_inconsistent)}, thr)
        over = odd.update(float(m.ego_speed))
        n_unavail += bool(m.ego_motion_lost or over)
        ref_mode = sm.step(ref, radar_stream_lost=bool(m.radar_stream_lost), unavailable=bool(m.ego_motion_lost or over))
        node_vals = {k: float(getattr(m, f)) for k, f in METRICS.items()}
        for k in METRICS:
            r = ref["camera"][k]
            worst[k] = max(worst[k], abs(node_vals[k] - r) / max(1.0, abs(r)))
        node_reasons = sorted(v for b, v in REASONS.items() if m.reasons & b)
        flags_ok = (m.camera_lost == ref["camera_lost"] and m.radar_lost == ref["radar_lost"]
                    and node_reasons == sorted(ref["reasons"]) and MODES[m.frame_mode] == ref["mode"]
                    and m.camera_frozen == frozen and (m.cam_change == change)    # exact: integer sums both sides
                    and share_ok and bool(m.over_speed) == over)
        mode_ok = MODES[m.mode] == ref_mode
        flag_fail += not flags_ok
        mode_fail += not mode_ok
        if (not flags_ok or not mode_ok) and first_fail is None:
            first_fail = (s, MODES[m.frame_mode], ref["mode"], MODES[m.mode], ref_mode, node_reasons, ref["reasons"])
        rows.append({"t": (s - t0) * 1e-9, "node": node_vals, "node_mode": MODES[m.mode],
                     "frame_mode": MODES[m.frame_mode], "reasons": node_reasons,
                     "radar_points": int(m.radar_points), "ms": float(m.processing_ms),
                     "stuck_share": float(m.cam_stuck_share), "ego_speed": float(m.ego_speed)})
        bar.append((drive_t(arrival), MODES[m.mode]))
    bar.sort()

    metric_ok = all(v <= args.tol for v in worst.values())
    active = Counter(r["node_mode"] for r in rows)
    per_frame = Counter(r["frame_mode"] for r in rows)
    reasons = Counter(x for r in rows for x in r["reasons"])
    ms = np.array([r["ms"] for r in rows])
    no_radar = sum(r["radar_points"] == 0 for r in rows)
    t_on = (fault["first_affected_ns"] - t0) * 1e-9 if fault else float("inf")
    false_alarms = sum(r["node_mode"] != "NOMINAL" for r in rows if args.startup <= r["t"] < t_on)
    print(f"camera metrics, worst relative error (tol {args.tol:g}): "
          + ", ".join(f"{k} {v:.2e}" for k, v in worst.items()))
    print(f"per-step flags (camera_lost, radar_lost, reasons, frame mode, frozen, frame change, stuck share): "
          f"{len(events) - flag_fail}/{len(events)} identical; frozen frames {n_frozen}, blocked frames {n_blocked}, "
          f"frames out of ODD or without ego motion {n_unavail}")
    print(f"active mode after debouncing (frames + watchdog steps): {len(events) - mode_fail}/{len(events)} identical")
    if first_fail:
        print(f"  first mismatch at stamp {first_fail[0]}: frame mode node {first_fail[1]} / python {first_fail[2]}, "
              f"active node {first_fail[3]} / python {first_fail[4]}, reasons node {first_fail[5]} / python {first_fail[6]}")
    if missing:
        print(f"camera frames without a health message: {len(missing)} (first {missing[0]})")
    print("frames by active mode: " + ", ".join(f"{k} {active.get(k, 0)}" for k in MODES))
    print("frames by single-frame mode: " + ", ".join(f"{k} {per_frame.get(k, 0)}" for k in MODES))
    print(f"degradation reasons (frames): {dict(reasons) or 'none'}; frames without radar features: {no_radar}")
    print(f"false alarms (non-NOMINAL frames after the first {args.startup:g} s{', before the fault' if fault else ''}): {false_alarms}")
    print(f"processing per frame (decode + resize + checks): median {np.median(ms):.2f} ms, p99 {np.percentile(ms, 99):.2f} ms, "
          f"max {ms.max():.2f} ms")

    result = {}
    fault_box = None
    if fault:
        t_off = (fault["last_affected_ns"] - t0) * 1e-9
        det = next(((t, mode) for t, mode in bar if t >= t_on - 1e-6 and mode != "NOMINAL"), None)
        detected = det is not None and det[0] <= t_off + 1.0
        latency = (det[0] - t_on) * 1e3 if detected else None
        # wheel faults (REQ_SYS_008): flagged only after 0.5 m/s for > 1 s, so 1.0 s + one scan + one frame (1.3 s);
        # a slip shorter than 1 s must NOT be reported
        wheel = fault["fault"].startswith("wheel_")
        req_ms = 1300.0 if wheel else REQ_LATENCY_MS
        must_not = fault["fault"] == "wheel_slip06"
        rec = next((t for t, mode in bar if t > t_off and mode == "NOMINAL"), None) if detected else None
        recovery = (rec - t_off) * 1e3 if rec is not None else None
        modes_in = Counter(mode for t, mode in bar if t_on <= t <= t_off)
        result = {"fault": fault["fault"], "detected": bool(detected), "latency_ms": latency,
                  "req_latency_ms": req_ms, "must_not_report": must_not,
                  "latency_met": bool(not detected) if must_not else bool(detected and latency <= req_ms),
                  "detected_mode": det[1] if detected else None, "recovery_ms": recovery,
                  "modes_during_fault": dict(modes_in), "fault_window_s": [t_on, t_off]}
        fault_box = (t_on, t_off, det[0] if detected else None)
        if detected:
            verdict = ("must not be reported: NOT met" if must_not
                       else f"{req_ms:.0f} ms: " + ("met" if result["latency_met"] else "NOT met"))
            head = f"detected as {det[1]} after {latency:.0f} ms (requirement {verdict})"
        else:
            head = "not reported (requirement: must not be reported: met)" if must_not else "NOT DETECTED"
        print(f"FAULT {fault['fault']}: {head}"
              + (f"; back to NOMINAL {recovery:.0f} ms after the last faulty sample" if recovery is not None else "; no recovery seen"))
        print(f"  active modes while the fault was on: {dict(modes_in)}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = out.with_suffix(".png")
    name = Path(args.bag).name
    title = f"Safety monitor on {name}: camera health vs calibrated thresholds"
    if fault:
        title = (f"Fault {fault['fault']} on {name}: " + (f"detected as {result['detected_mode']} after {result['latency_ms']:.0f} ms"
                 if result["detected"] else "NOT detected"))
    plot(rows, bar, thr, fig, title, fault_box)
    equivalent = metric_ok and flag_fail == 0 and mode_fail == 0 and not missing
    status = equivalent and (fault is not None or n_watchdog == 0)
    out.write_text(json.dumps({
        "bag": args.bag, "frames": len(rows), "missing": len(missing), "watchdog_steps": n_watchdog,
        "worst_rel_error": worst, "tol": args.tol, "flag_mismatches": flag_fail, "mode_mismatches": mode_fail,
        "active_modes": dict(active), "frame_modes": dict(per_frame), "reasons": dict(reasons),
        "false_alarms": false_alarms, "frames_without_radar": no_radar, "frozen_frames": n_frozen,
        "blocked_frames": n_blocked,
        "camera_watchdog_steps": n_cam_wd,
        "ms_median": float(np.median(ms)), "ms_p99": float(np.percentile(ms, 99)),
        "equivalent": bool(equivalent), "pass": bool(status), "fault": result, "bar": bar, "series": rows}, indent=1))
    print(f"figure: {fig}")
    print(("PASS" if status else "FAIL") + (" (C++ = Python; the requirement verdict is the FAULT line)" if fault else ""))
    sys.exit(0 if status else 1)


if __name__ == "__main__":
    main()
