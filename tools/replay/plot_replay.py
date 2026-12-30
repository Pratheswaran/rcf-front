"""Figure of one whole-chain replay (Week 10): what the car saw, what it tracked and what the AEB demo decided.

Top row (needs --bag, the replayed recording): the front camera at four moments A-D, with every tracked object
the AEB received drawn as a box (ID; the AEB's critical target in red with its TTC), and a bird's-eye view at
the most critical moment: ego car, predicted path corridor (curved with the ego yaw rate), tracked objects
with velocity arrows. One of the moments is the most critical one, marked in red (first warning/braking, else
the closest TTC while the AEB was active); the others are spread over the drive.
Below, on a shared time axis (each panel with its own single y-axis), with the moments A-D marked:
  1. ego speed                      - the AEB is off below 10 km/h
  2. closest in-path time-to-collision, with the FCW / partial / full braking thresholds as bands;
     stretches where the AEB is off (< 10 km/h) are greyed out, the marked minimum is the active one
  3. AEB state                      - OFF / STANDBY / FCW / PARTIAL / FULL as a colour strip
  4. confirmed tracks               - how many objects the tracker reported
--variant re-runs the AEB decision offline with the Python reference on the recorded tracks (straight,
no_confirm, lateral, no_oncoming), to see what another configuration would have done on the same drive.
Reads the JSON written by check_aeb.py (series + summary); writes a PNG. Camera images are nuScenes data
(CC BY-NC-SA): the figure stays under outputs/ and is not committed.

Example:
    python tools/replay/plot_replay.py --check outputs/replay/aeb_check.json --name scene-0061 \
        --bag outputs/mcap/scene-0061
"""
from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = "#257de0"
STATE_COLORS = ["#d9d9d9", "#0aac23", "#fbb315", "#f18a59", "#dc3c3d"]   # off, standby(good), warning, serious, critical
STATE_LABELS = ["Off (<10 km/h)", "Standby", "FCW warning", "Partial brake", "Full brake"]
TARGET = "#dc3c3d"
TTC_MAX = 8.0
BOX_HEIGHT = 1.6          # tracks carry no height in the AEB input; boxes are drawn 1.6 m tall
CORRIDOR_HALF = 1.0       # AebParams.corridor_half_width


def style(ax, ylabel):
    ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=TEXT2, labelsize=8)


def quat_matrix(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def load_camera(bag: Path, stamps_ns, tol_ns=5_000_000):
    """JPEGs nearest to the given camera stamps (within tol_ns), intrinsics K and the camera mounting
    (R, t: base_link from camera). Matching is by nearest stamp: a stamp stored as float seconds loses
    ~100 ns of precision, so exact equality would miss every frame."""
    from rosbags.highlevel import AnyReader
    want = list(stamps_ns)
    best, K, mount = {w: (tol_ns + 1, None) for w in want}, None, None
    with AnyReader([bag]) as reader:
        conns = [c for c in reader.connections
                 if c.topic in ("/camera/front/image/compressed", "/camera/front/camera_info", "/tf")]
        for conn, _, raw in reader.messages(connections=conns):
            if conn.topic == "/tf" and mount is not None:
                continue
            if conn.topic == "/camera/front/camera_info" and K is not None:
                continue
            m = reader.deserialize(raw, conn.msgtype)
            if conn.topic == "/tf":
                for tr in m.transforms:
                    if tr.child_frame_id == "cam_front":
                        q, p = tr.transform.rotation, tr.transform.translation
                        mount = (quat_matrix(q.x, q.y, q.z, q.w), np.array([p.x, p.y, p.z]))
            elif conn.topic == "/camera/front/camera_info":
                K = np.array(m.k, float).reshape(3, 3)
            else:
                ns = int(m.header.stamp.sec) * 1_000_000_000 + int(m.header.stamp.nanosec)
                for w in want:
                    d = abs(ns - w)
                    if d < best[w][0]:
                        best[w] = (d, bytes(m.data))
    images = {w: b for w, (d, b) in best.items() if b is not None}
    return images, K, mount


def project(K, mount, p_base):
    """base_link point -> (u, v, depth) in the camera image (optical frame: z forward), None if behind."""
    R, t = mount
    pc = R.T @ (np.asarray(p_base, float) - t)
    if pc[2] < 1.0:
        return None
    return K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2], pc[2]


def draw_camera(ax, jpeg, K, mount, frame, label, critical):
    from PIL import Image
    img = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"))
    h, w = img.shape[:2]
    ax.imshow(img)
    for o in frame["objs"]:
        tid, x, y, _, _, length, width, _ = o
        base = project(K, mount, (x - 0.5 * length, y, 0.0))      # near face, ground
        top = project(K, mount, (x - 0.5 * length, y, BOX_HEIGHT))
        if base is None or top is None:
            continue
        half = 0.5 * K[0, 0] * width / base[2]
        is_target = tid == frame["target"]
        color = TARGET if is_target else "#3fa0ff"
        ax.add_patch(Rectangle((base[0] - half, top[1]), 2 * half, base[1] - top[1], fill=False,
                               edgecolor=color, linewidth=2.2 if is_target else 1.2))
        txt = f"{tid}" + (f"  TTC {frame['ttc']:.1f} s" if is_target and frame["ttc"] is not None else "")
        ax.text(base[0] - half, top[1] - 6, txt, color="white", fontsize=6.5 if not is_target else 7.5,
                bbox=dict(facecolor=color, edgecolor="none", pad=1.2, alpha=0.9))
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor(TARGET if critical else AXIS)
        s.set_linewidth(2.5 if critical else 1)
    state = STATE_LABELS[frame["state"]].split(" (")[0]
    ax.set_title(f"{label}  t = {frame['t']:.1f} s  |  {frame['ego_speed'] * 3.6:.0f} km/h  |  {state}",
                 color=TARGET if critical else TEXT, fontsize=8, loc="left")


def draw_bev(ax, frame, label):
    v, w = frame["ego_speed"], frame["ego_yaw_rate"]
    kappa = w / v if v > 1.0 else 0.0
    xs = np.linspace(0, 50, 60)
    yc = 0.5 * kappa * xs ** 2
    ax.fill_betweenx(xs, -(yc + CORRIDOR_HALF), -(yc - CORRIDOR_HALF), color=SERIES, alpha=0.12, linewidth=0)
    ax.plot(-yc, xs, color=SERIES, linewidth=1, linestyle=(0, (4, 3)))
    ax.add_patch(Rectangle((-0.95, -1.0), 1.9, 4.8, color="#191919"))          # ego (base_link = rear axle)
    for o in frame["objs"]:
        tid, x, y, vx, vy, length, width, _ = o
        is_target = tid == frame["target"]
        c = TARGET if is_target else "#8a8a8a"
        ax.add_patch(Rectangle((-y - 0.5 * width, x - 0.5 * length), width, length, color=c, alpha=0.9))
        if math.hypot(vx, vy) > 0.5:
            ax.annotate("", xy=(-(y + vy), x + vx), xytext=(-y, x),
                        arrowprops=dict(arrowstyle="->", color=c, linewidth=1))
        if is_target:
            ax.text(-y + 0.5 * width + 0.8, x, f"{tid}", color=TARGET, fontsize=7.5, va="center")
    ax.set_xlim(-15, 15)
    ax.set_ylim(-3, 50)
    ax.set_aspect("equal")
    ax.tick_params(colors=TEXT2, labelsize=7)
    ax.set_xticks([-10, 0, 10])
    ax.set_xticklabels(["10 m L", "0", "10 m R"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_title(f"{label}  bird's-eye view\n(blue = predicted path corridor)", color=TEXT, fontsize=8, loc="left")


def pick_moments(ser):
    n = len(ser)
    crit = next((k for k, f in enumerate(ser) if f["state"] >= 2), None)
    if crit is None:
        active = [k for k, f in enumerate(ser) if f["state"] >= 1 and f["ttc"] is not None]
        crit = min(active, key=lambda k: ser[k]["ttc"]) if active else n // 2
    picks = [int(q * (n - 1)) for q in (0.05, 0.35, 0.65, 0.95)]
    j = min(range(4), key=lambda i: abs(picks[i] - crit))
    picks[j] = crit
    picks = sorted(set(picks))
    return picks, crit


VARIANTS = {"straight": dict(curved_path=False, ignore_oncoming=False),
            "no_confirm": dict(confirm_s=0.0, ignore_oncoming=False),
            "lateral": dict(lateral_prediction=True, ignore_oncoming=False),
            "no_oncoming": dict(ignore_oncoming=True), "with_oncoming": dict(ignore_oncoming=False)}


def apply_variant(res, name):
    """Recompute state, target and TTC per frame with an AEB variant (Python reference, same inputs)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "perception"))
    from rcf.aeb import FCW, PARTIAL_BRAKE, STATE_NAMES, Aeb, AebParams, Target
    aeb = Aeb(AebParams(**VARIANTS[name]))
    per, fcw, brake, prev, min_ttc = [0] * 5, 0, 0, 0, math.inf
    for f in res["series"]:
        c = aeb.step(f["t_abs"], f["ego_speed"], f["ego_yaw_rate"], [Target(int(o[0]), *o[1:]) for o in f["objs"]],
                     f["degraded"])
        f["state"], f["target"], f["ttc"] = c.state, c.target_id, None if math.isinf(c.ttc) else c.ttc
        per[c.state] += 1
        fcw += c.state == FCW and prev < FCW
        brake += c.state >= PARTIAL_BRAKE and prev < PARTIAL_BRAKE
        prev = c.state
        if c.state >= 1:
            min_ttc = min(min_ttc, c.ttc)
    res.update(frames_per_state=dict(zip(STATE_NAMES, per)), fcw_activations=fcw, brake_activations=brake,
               min_ttc_s=None if math.isinf(min_ttc) else min_ttc)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", default="outputs/replay/aeb_check.json")
    ap.add_argument("--name", default="replay")
    ap.add_argument("--bag", default=None, help="the replayed recording, for the camera row (optional)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ttc-thresholds", default="2.6,1.6,1.0")
    ap.add_argument("--variant", choices=sorted(VARIANTS), default=None,
                    help="re-run the AEB offline with this variant (default: the deployed C++ decisions)")
    args = ap.parse_args()
    res = json.loads(Path(args.check).read_text())
    if args.variant:
        res = apply_variant(res, args.variant)
    ser = res["series"]
    t = [f["t"] for f in ser]
    fcw, partial, full = (float(x) for x in args.ttc_thresholds.split(","))

    picks, crit = pick_moments(ser)
    letters = "ABCD"[:len(picks)]
    cam = None
    if args.bag and Path(args.bag).exists() and "t_abs" in ser[0]:
        stamps = {k: int(ser[k]["stamp_ns"]) if "stamp_ns" in ser[k] else int(round(ser[k]["t_abs"] * 1e9))
                  for k in picks}
        try:
            images, K, mount = load_camera(Path(args.bag), stamps.values())
            if K is not None and mount is not None and all(s in images for s in stamps.values()):
                cam = (images, K, mount, stamps)
            else:
                print("camera row skipped: images or calibration not found in the recording")
        except Exception as exc:  # the timeline is still useful without the camera row
            print(f"camera row skipped: {exc}")

    rows = [2, 3, 0.8, 1.6]
    if cam:
        fig = plt.figure(figsize=(13, 13))
        outer = fig.add_gridspec(2, 1, height_ratios=[5.2, 6.5], hspace=0.12)
        top = outer[0].subgridspec(2, 3, width_ratios=[1, 1, 0.62], wspace=0.06, hspace=0.18)
        cells = [top[0, 0], top[0, 1], top[1, 0], top[1, 1]]
        for i, k in enumerate(picks):
            draw_camera(fig.add_subplot(cells[i]), cam[0][cam[3][k]], cam[1], cam[2], ser[k], letters[i], k == crit)
        draw_bev(fig.add_subplot(top[:, 2]), ser[crit], letters[picks.index(crit)])
        low = outer[1].subgridspec(4, 1, height_ratios=rows, hspace=0.45)
        axes = [fig.add_subplot(low[r]) for r in range(4)]
        for a in axes[1:]:
            a.sharex(axes[0])
    else:
        fig, axes = plt.subplots(4, 1, figsize=(10, 7.2), sharex=True,
                                 gridspec_kw={"height_ratios": rows, "hspace": 0.45})
    fig.patch.set_facecolor("white")

    ax = axes[0]
    ax.plot(t, [f["ego_speed"] * 3.6 for f in ser], color=SERIES, linewidth=2)
    ax.axhline(10.0, color=AXIS, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(t[-1], 10.0, " 10 km/h: AEB active above", color=TEXT2, fontsize=8, va="bottom", ha="right")
    ax.set_ylim(bottom=0)
    style(ax, "Ego speed (km/h)")

    ax = axes[1]
    for lo, hi, c, lab in ((0, full, STATE_COLORS[4], "full brake"), (full, partial, STATE_COLORS[3], "partial brake"),
                           (partial, fcw, STATE_COLORS[2], "FCW warning")):
        ax.axhspan(lo, hi, color=c, alpha=0.14, linewidth=0)
        ax.text(t[0], (lo + hi) / 2, f" {lab} zone", color=TEXT2, fontsize=7.5, va="center")
    seg_t, seg_v = [], []
    for f in ser:                                   # gaps where no object is in path (TTC infinite)
        if f["ttc"] is None or f["ttc"] > TTC_MAX:
            if seg_t:
                ax.plot(seg_t, seg_v, color=SERIES, linewidth=2)
            seg_t, seg_v = [], []
        else:
            seg_t.append(f["t"])
            seg_v.append(f["ttc"])
    if seg_t:
        ax.plot(seg_t, seg_v, color=SERIES, linewidth=2)
    k0 = 0                                          # grey out stretches where the AEB is off (< 10 km/h)
    while k0 < len(ser):
        if ser[k0]["state"] == 0:
            k1 = k0
            while k1 + 1 < len(ser) and ser[k1 + 1]["state"] == 0:
                k1 += 1
            t1 = ser[k1 + 1]["t"] if k1 + 1 < len(ser) else ser[k1]["t"] + 0.08
            ax.axvspan(ser[k0]["t"], t1, color=STATE_COLORS[0], alpha=0.45, linewidth=0)
            ax.text((ser[k0]["t"] + t1) / 2, TTC_MAX * 0.94, "AEB off (< 10 km/h):\nnot acted on", color=TEXT2,
                    fontsize=7.5, ha="center", va="top")
            k0 = k1 + 1
        else:
            k0 += 1
    m = res.get("min_ttc_s")                        # closest TTC while the AEB was active (state >= standby)
    if m is not None and m <= TTC_MAX:
        i = min((k for k in range(len(ser)) if ser[k]["state"] >= 1 and ser[k]["ttc"] is not None),
                key=lambda k: ser[k]["ttc"])
        ax.plot([ser[i]["t"]], [m], "o", color=SERIES, markersize=8, markeredgecolor="white", markeredgewidth=2)
        ax.annotate(f"closest while active {m:.1f} s", (ser[i]["t"], m), textcoords="offset points", xytext=(8, -12),
                    color=TEXT, fontsize=8)
    ax.set_ylim(0, TTC_MAX)
    style(ax, "Closest in-path TTC (s)\n(gap = nothing in path)")

    ax = axes[2]
    for k, f in enumerate(ser):
        t1 = ser[k + 1]["t"] if k + 1 < len(ser) else f["t"] + 0.08
        ax.axvspan(f["t"], t1, color=STATE_COLORS[f["state"]], linewidth=0)
    ax.set_yticks([])
    style(ax, "AEB state")
    ax.grid(False)
    ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(STATE_COLORS, STATE_LABELS)], ncol=5, fontsize=7.5,
              loc="lower right", bbox_to_anchor=(1.0, 1.02), frameon=False, labelcolor=TEXT2,
              handlelength=1.2, columnspacing=1.0, borderaxespad=0)

    ax = axes[3]
    ax.step(t, [f["tracks"] for f in ser], where="post", color=SERIES, linewidth=2)
    ax.set_ylim(bottom=0)
    style(ax, "Confirmed tracks")
    ax.set_xlabel("Time in drive (s)", color=TEXT2, fontsize=9)
    for a in axes[:3]:
        a.xaxis.set_tick_params(labelbottom=False)
    for i, k in enumerate(picks):                   # moments A-D on every timeline panel
        for a in axes:
            a.axvline(ser[k]["t"], color=TARGET if k == crit else TEXT2, linewidth=1, linestyle=(0, (2, 2)), alpha=0.8)
        axes[0].text(ser[k]["t"], axes[0].get_ylim()[1], letters[i], color=TARGET if k == crit else TEXT,
                     fontsize=9, ha="center", va="bottom", fontweight="bold")

    st = res["frames_per_state"]

    def n(k, word):
        return f"{k} {word}" + ("" if k == 1 else "s")

    fig.suptitle(f"{args.name}: {n(res['fcw_activations'], 'warning')}, {n(res['brake_activations'], 'braking')}  |  "
                 f"closest in-path TTC while active {('%.1f s' % m) if m is not None else 'none'}  |  "
                 + (f"OFFLINE VARIANT '{args.variant}' (Python re-run on the recorded tracks)" if args.variant else
                    f"C++ = Python in {res['frames'] - res['frames_with_mismatch']}/{res['frames']} frames"),
                 color=TEXT, fontsize=11, x=0.06, ha="left", y=0.968 if cam else 0.975)
    fig.text(0.06, 0.952 if cam else 0.935,
             f"Whole C++ chain replay (camera + radar -> fusion TensorRT -> tracker -> AEB demo). "
             f"Frames per state: off {st['OFF']}, standby {st['STANDBY']}, FCW {st['FCW']}, "
             f"partial {st['PARTIAL_BRAKE']}, full {st['FULL_BRAKE']}. Demonstration AEB, not a production system."
             + ("\nCamera: boxes are the tracked objects the AEB received (drawn 1.6 m tall at their near face); "
                "red = AEB target. The moment marked in red is the most critical one." if cam else ""),
             color=TEXT2, fontsize=7.5, ha="left", va="top" if cam else "baseline")
    suffix = f"_{args.variant}" if args.variant else ""
    out = Path(args.out or Path(args.check).parent / f"{args.name}{suffix}_timeline.png")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
