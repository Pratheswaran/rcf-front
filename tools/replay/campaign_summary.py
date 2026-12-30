"""Summary of a replay campaign (Week 10): AEB activations on real drives in which no collision occurred.

For every scene folder written by run_campaign.sh it reads the AEB and tracker checks (C++ vs Python) and the
per-frame AEB inputs, and counts warnings (FCW) and brakings (rising edges) per hour of driving above the
AEB's minimum speed. Besides the campaign configuration (curved path, oncoming included, recorded from the
C++ node; the node now ignores oncoming objects by default), variants
are re-run offline with the Python reference on the same tracks - valid because the node and the reference
were shown identical frame by frame on every scene:
    straight   straight-ahead corridor instead of the curved ego path
    no_confirm escalation without the confirmation timer (one-frame requests act at once)
    lateral    in path judged at the predicted lateral position when the object reaches the ego front
               (offline-only candidate; would need porting to the C++ node if adopted)
    oncoming   objects moving towards the ego faster than 2 m/s are ignored (trade-off: no head-on reaction)
The drives contain no collision, so a braking is at least unnecessary in hindsight; each activation is listed
with its scene and time so its timeline figure can be inspected. Writes summary.json, summary.md, summary.png.

Example:
    python tools/replay/campaign_summary.py --dir outputs/campaign
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "perception"))
from rcf.aeb import FCW, PARTIAL_BRAKE, Aeb, AebParams, Target  # noqa: E402

BASE = "curved (campaign node)"
VARIANTS = {   # all relative to the node recorded in the campaign (curved path, oncoming objects included)
    BASE: AebParams(ignore_oncoming=False, use_required_decel=False),
    "straight path": AebParams(curved_path=False, ignore_oncoming=False, use_required_decel=False),
    "no confirmation timer": AebParams(confirm_s=0.0, ignore_oncoming=False, use_required_decel=False),
    "lateral prediction (offline)": AebParams(lateral_prediction=True, ignore_oncoming=False,
                                              use_required_decel=False),
    "curved + ignore oncoming": AebParams(ignore_oncoming=True, use_required_decel=False),
    "+ required-decel staging (default, ADR-0021)": AebParams(ignore_oncoming=True, use_required_decel=True),
}


def episodes(states, times):
    """Rising edges into FCW and into braking, with their times."""
    fcw, brake, prev = [], [], 0
    for s, t in zip(states, times):
        if s >= FCW and prev < FCW:
            fcw.append(t)
        if s >= PARTIAL_BRAKE and prev < PARTIAL_BRAKE:
            brake.append(t)
        prev = s
    return fcw, brake


def rerun(series, params):
    aeb = Aeb(params)
    out = []
    for f in series:
        tg = [Target(int(o[0]), *o[1:]) for o in f["objs"]]
        out.append(aeb.step(f["t_abs"], f["ego_speed"], f["ego_yaw_rate"], tg, f["degraded"]).state)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default="outputs/campaign")
    args = ap.parse_args()
    root = Path(args.dir)
    scenes = sorted(p for p in root.iterdir() if (p / "aeb_check.json").exists())
    if not scenes:
        sys.exit(f"no scene results in {root}")
    min_speed = AebParams().min_speed
    res = {v: {"fcw": 0, "brake": 0, "events": []} for v in VARIANTS}
    active_s = total_s = 0.0
    frames = 0
    eq_fail, sanity_mismatch, n_frames_by_rate = [], 0, []
    for d in scenes:
        aeb_chk = json.loads((d / "aeb_check.json").read_text())
        trk_file = d / "tracker_check.json"
        trk_ok = trk_file.exists() and json.loads(trk_file.read_text()).get("pass", False)
        if not (aeb_chk["pass"] and trk_ok):
            eq_fail.append(d.name)
        ser = aeb_chk["series"]
        if len(ser) < 2:
            continue
        times = [f["t"] for f in ser]
        dts = [b - a for a, b in zip(times, times[1:])]
        dt_med = statistics.median(dts)
        dts.append(dt_med)
        n_frames_by_rate.append(1.0 / dt_med)
        frames += len(ser)
        total_s += sum(dts)
        active_s += sum(dt for f, dt in zip(ser, dts) if f["ego_speed"] >= min_speed)
        recorded = [f["state"] for f in ser]
        for name, params in VARIANTS.items():
            states = recorded if name == BASE else rerun(ser, params)
            if name == BASE:
                sanity_mismatch += sum(a != b for a, b in zip(rerun(ser, params), recorded))
            fcw, brake = episodes(states, times)
            res[name]["fcw"] += len(fcw)
            res[name]["brake"] += len(brake)
            res[name]["events"] += [{"scene": d.name, "t": round(t, 1), "kind": "FCW"} for t in fcw]
            res[name]["events"] += [{"scene": d.name, "t": round(t, 1), "kind": "braking"} for t in brake]
    hours = active_s / 3600.0
    for v in res.values():
        v["fcw_per_hour"] = v["fcw"] / hours if hours else None
        v["brake_per_hour"] = v["brake"] / hours if hours else None
    summary = {"scenes": len(scenes), "frames": frames, "camera_rate_hz_median": statistics.median(n_frames_by_rate),
               "driving_minutes": total_s / 60, "active_minutes": active_s / 60,
               "scenes_failing_cpp_python_checks": eq_fail, "offline_rerun_vs_node_state_mismatches": sanity_mismatch,
               "variants": res}
    (root / "summary.json").write_text(json.dumps(summary, indent=2))

    lines = [f"# Replay campaign: {len(scenes)} scenes, {total_s / 60:.1f} min of driving "
             f"({active_s / 60:.1f} min above {min_speed * 3.6:.0f} km/h), camera {summary['camera_rate_hz_median']:.1f} Hz", "",
             f"C++ = Python (tracker and AEB checks) in {len(scenes) - len(eq_fail)} / {len(scenes)} scenes; "
             f"offline re-run vs node: {sanity_mismatch} state mismatches.", "",
             "| Variant | Warnings (FCW) | per hour | Brakings | per hour |", "|---|---|---|---|---|"]
    for name, v in res.items():
        lines.append(f"| {name} | {v['fcw']} | {v['fcw_per_hour']:.2f} | {v['brake']} | {v['brake_per_hour']:.2f} |")
    lines += ["", "Activations (inspect each scene's timeline figure):", ""]
    for name, v in res.items():
        for e in sorted(v["events"], key=lambda e: (e["scene"], e["t"])):
            lines.append(f"- {name}: {e['kind']} in {e['scene']} at {e['t']} s")
    (root / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:4 + len(res) + 3]))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    names = list(res)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
    for ax, key, color, title in ((axes[0], "fcw_per_hour", "#fbb315", "Warnings (FCW) per hour"),
                                  (axes[1], "brake_per_hour", "#dc3c3d", "Brakings per hour")):
        vals = [res[n][key] for n in names]
        counts = [res[n]["fcw" if key == "fcw_per_hour" else "brake"] for n in names]
        y = list(range(len(names)))[::-1]
        ax.barh(y, vals, color=color, height=0.55)
        for yi, v, c in zip(y, vals, counts):
            ax.text(v, yi, f"  {v:.1f}/h  ({c})", va="center", color=TEXT, fontsize=8.5)
        ax.set_yticks(y)
        ax.set_yticklabels(names if ax is axes[0] else [], color=TEXT2, fontsize=9)
        ax.set_title(title, color=TEXT, fontsize=10, loc="left")
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.tick_params(colors=TEXT2, labelsize=8)
        ax.set_xlim(0, max(vals + [0.1]) * 1.45)
    fig.suptitle(f"AEB demo on {len(scenes)} real drives without collisions: {active_s / 60:.0f} min above "
                 f"{min_speed * 3.6:.0f} km/h, camera {summary['camera_rate_hz_median']:.0f} Hz", color=TEXT, fontsize=11,
                 x=0.02, ha="left", y=1.06)
    fig.text(0.02, -0.04, "Campaign node = recorded from the C++ chain (identical to Python on every frame); other variants "
             "re-run offline on the same tracks. (n) = number of activations.", color=TEXT2, fontsize=7.5)
    fig.savefig(root / "summary.png", dpi=130, bbox_inches="tight")
    print(f"wrote {root / 'summary.md'}, {root / 'summary.png'}")


if __name__ == "__main__":
    main()
