"""Timeline figure of one whole-chain replay (Week 10): what the AEB demo saw and decided, frame by frame.

Four panels on a shared time axis (each with its own single y-axis):
  1. ego speed                      - the AEB is off below 10 km/h
  2. closest in-path time-to-collision, with the FCW / partial / full braking thresholds as bands;
     stretches where the AEB is off (< 10 km/h) are greyed out, the marked minimum is the active one
  3. AEB state                      - OFF / STANDBY / FCW / PARTIAL / FULL as a colour strip
  4. confirmed tracks               - how many objects the tracker reported
Reads the JSON written by check_aeb.py (series + summary); writes a PNG.

Example:
    python tools/replay/plot_replay.py --check outputs/replay/aeb_check.json --name scene-0061
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = "#257de0"
STATE_COLORS = ["#d9d9d9", "#0aac23", "#fbb315", "#f18a59", "#dc3c3d"]   # off, standby(good), warning, serious, critical
STATE_LABELS = ["Off (<10 km/h)", "Standby", "FCW warning", "Partial brake", "Full brake"]
TTC_MAX = 8.0


def style(ax, ylabel):
    ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=TEXT2, labelsize=8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", default="outputs/replay/aeb_check.json")
    ap.add_argument("--name", default="replay")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ttc-thresholds", default="2.6,1.6,1.0")
    args = ap.parse_args()
    res = json.loads(Path(args.check).read_text())
    ser = res["series"]
    t = [f["t"] for f in ser]
    fcw, partial, full = (float(x) for x in args.ttc_thresholds.split(","))

    fig, axes = plt.subplots(4, 1, figsize=(10, 7.2), sharex=True,
                             gridspec_kw={"height_ratios": [2, 3, 0.8, 1.6], "hspace": 0.45})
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
    axes[2].xaxis.set_tick_params(labelbottom=False)

    st = res["frames_per_state"]
    def n(k, word):
        return f"{k} {word}" + ("" if k == 1 else "s")

    fig.suptitle(f"{args.name}: {n(res['fcw_activations'], 'warning')}, {n(res['brake_activations'], 'braking')}  |  "
                 f"closest in-path TTC while active {('%.1f s' % m) if m is not None else 'none'}  |  "
                 f"C++ = Python in {res['frames'] - res['frames_with_mismatch']}/{res['frames']} frames",
                 color=TEXT, fontsize=11, x=0.06, ha="left", y=0.975)
    fig.text(0.06, 0.935, f"Whole C++ chain replay (camera + radar -> fusion TensorRT -> tracker -> AEB demo). "
             f"Frames per state: off {st['OFF']}, standby {st['STANDBY']}, FCW {st['FCW']}, "
             f"partial {st['PARTIAL_BRAKE']}, full {st['FULL_BRAKE']}. Demonstration AEB, not a production system.",
             color=TEXT2, fontsize=7.5, ha="left")
    out = Path(args.out or Path(args.check).parent / f"{args.name}_timeline.png")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
