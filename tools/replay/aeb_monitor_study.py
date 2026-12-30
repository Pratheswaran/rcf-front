"""Safety monitor -> AEB demo, end to end (REQ_SYS_015): does a degraded sensor cap the AEB at a warning?

Design (A/B on the same recording, so perception is identical within each pair):
    clean   monitor off / on      control: a healthy monitor must not change the AEB
    fault   monitor off / on      for each fault (glare, blur, radar stream stop) switched on shortly before
                                  the AEB event of the drive: off = what the AEB does on the faulty input
                                  without supervision, on = the same with /safety/degraded from the monitor
Checks per run: the C++ AEB equals the Python reference given the degraded flag it used (check_aeb.py), and
the REQ_SYS_015 rule itself: no braking stage is ENTERED in a frame where the degraded flag is set (braking
already in progress may continue by design).

Two commands:
    window   print "START DURATION" for inject_faults.py: the fault starts `--lead` s before the first FCW of
             the reference run and lasts `--duration` s (times relative to the first message of the bag)
    summary  table + figure from the run folders

Example (inside the dev container; normally started by run_aeb_monitor_study.sh):
    python tools/replay/aeb_monitor_study.py summary --dir outputs/aeb_monitor
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

STATE_COLORS = ["#d9d9d9", "#0aac23", "#fbb315", "#f18a59", "#dc3c3d"]
STATE_LABELS = ["Off (<10 km/h)", "Standby", "FCW warning", "Partial brake", "Full brake"]
FCW, PARTIAL = 2, 3
CASES = ("clean", "cam_glare", "cam_blur", "radar_loss")
LABEL = {"clean": "No fault", "cam_glare": "Camera: low-sun glare", "cam_blur": "Camera: heavy blur",
         "radar_loss": "Radar: stream stops"}


def first_message_ns(bag: Path) -> int:
    from rosbags.highlevel import AnyReader
    with AnyReader([bag]) as reader:
        for _, t, _ in reader.messages():
            return int(t)
    raise SystemExit(f"empty bag {bag}")


def cmd_window(args) -> None:
    ser = json.loads(Path(args.check).read_text())["series"]
    fcw = next((f for f in ser if f["state"] >= FCW), None)
    if fcw is None:
        raise SystemExit(f"no FCW in {args.check}: nothing to supervise")
    t0 = first_message_ns(Path(args.bag)) * 1e-9
    start = max(0.5, fcw["t_abs"] - t0 - args.lead)
    if args.json:
        Path(args.json).write_text(json.dumps({"start_s": start, "duration_s": args.duration, "t0_abs": t0,
                                               "fcw_t_abs": fcw["t_abs"], "lead_s": args.lead}, indent=1))
    print(f"{start:.3f} {args.duration:.3f}")


def entered_brakes(ser) -> tuple[int, int]:
    """(brake entries, brake entries in a frame with the degraded flag set)."""
    n = bad = 0
    prev = 0
    for f in ser:
        if f["state"] >= PARTIAL and prev < PARTIAL:
            n += 1
            bad += f["degraded"]
        prev = f["state"]
    return n, bad


def cmd_summary(args) -> None:
    d = Path(args.dir)
    runs = {}
    for c in CASES:
        for mon in ("off", "on"):
            p = d / f"{c}_{mon}" / "aeb_check.json"
            if p.exists():
                runs[(c, mon)] = json.loads(p.read_text())
    if not runs:
        raise SystemExit(f"no runs in {d}")
    window = json.loads((d / "window.json").read_text()) if (d / "window.json").exists() else None
    print(f"\nSafety monitor -> AEB on {args.name} (fault window {window['start_s']:.1f}-{window['start_s'] + window['duration_s']:.1f} s"
          f" after the first message)" if window else f"\nSafety monitor -> AEB on {args.name}")
    print(f"{'case':<24}{'monitor':<9}{'FCW':>5}{'brakes':>8}{'degraded frames':>17}{'brakes entered while degraded':>31}{'C++=Py':>8}")
    rows = []
    for (c, mon), r in runs.items():
        ser = r["series"]
        n_brake, bad = entered_brakes(ser)
        n_deg = sum(f["degraded"] for f in ser)
        rows.append({"case": c, "monitor": mon, "fcw": r["fcw_activations"], "brakes": r["brake_activations"],
                     "degraded_frames": n_deg, "frames": len(ser), "brakes_entered_degraded": bad, "equivalent": r["pass"]})
        print(f"{LABEL[c]:<24}{mon:<9}{r['fcw_activations']:>5}{r['brake_activations']:>8}{f'{n_deg}/{len(ser)}':>17}"
              f"{bad:>31}{'yes' if r['pass'] else 'NO':>8}")
    rule_ok = all(x["brakes_entered_degraded"] == 0 for x in rows)
    n_bad = sum(x["brakes_entered_degraded"] > 0 for x in rows)
    print(f"REQ_SYS_015 rule (no braking stage entered while degraded): "
          + ("held in all runs" if rule_ok else f"VIOLATED in {n_bad} run(s)")
          + f"; C++ = Python in {sum(x['equivalent'] for x in rows)}/{len(rows)} runs")
    (d / "summary.json").write_text(json.dumps({"window": window, "rows": rows, "rule_ok": rule_ok}, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    keys = list(runs)
    fig, axes = plt.subplots(len(keys), 1, figsize=(11, 0.62 * len(keys) + 1.9), sharex=True)
    axes = [axes] if len(keys) == 1 else axes
    t_ref = None
    for ax, k in zip(axes, keys):
        ser = runs[k]["series"]
        t_ref = t_ref if t_ref is not None else (window["t0_abs"] if window else ser[0]["t_abs"])
        for f, nxt in zip(ser, ser[1:] + [None]):
            t1 = nxt["t_abs"] if nxt else f["t_abs"] + 0.5
            ax.axvspan(f["t_abs"] - t_ref, t1 - t_ref, ymin=0.25, ymax=1.0, color=STATE_COLORS[f["state"]], lw=0)
            if f["degraded"]:
                ax.axvspan(f["t_abs"] - t_ref, t1 - t_ref, ymin=0.0, ymax=0.2, color="#8e5bb5", lw=0)
        if window and k[0] != "clean":
            ax.axvspan(window["start_s"], window["start_s"] + window["duration_s"], ymin=0.88, ymax=1.0, color="#333", lw=0)
        ax.set_yticks([])
        ax.set_ylabel(f"{LABEL[k[0]]}\nmonitor {k[1]}", rotation=0, ha="right", va="center", fontsize=8.5)
        r = next(x for x in rows if (x["case"], x["monitor"]) == k)
        ax.text(1.005, 0.5, f"FCW {r['fcw']} · brake {r['brakes']}", transform=ax.transAxes, va="center", fontsize=9,
                fontweight="bold", color="#dc3c3d" if r["brakes"] else "#111")
    axes[-1].set_xlabel("time since first message [s]   (top: AEB state; thin purple strip: monitor says degraded; "
                        "black strip: fault on)")
    handles = [Patch(color=c, label=l) for c, l in zip(STATE_COLORS, STATE_LABELS)] + [Patch(color="#8e5bb5", label="degraded")]
    fig.legend(handles=handles, ncol=6, fontsize=8, loc="lower center", frameon=False)
    fig.suptitle(f"Safety monitor -> AEB demo on {args.name}: same recording with the monitor off and on", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 0.88, 1))
    out = d / f"{args.name}_aeb_monitor.png"
    fig.savefig(out, dpi=120)
    print(f"figure: {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("window")
    w.add_argument("--check", required=True, help="aeb_check.json of the reference run")
    w.add_argument("--bag", required=True)
    w.add_argument("--lead", type=float, default=2.0)
    w.add_argument("--duration", type=float, default=5.0)
    w.add_argument("--json", default=None, help="also write the window here (used by the summary figure)")
    s = sub.add_parser("summary")
    s.add_argument("--dir", default="outputs/aeb_monitor")
    s.add_argument("--name", default="scene-0003")
    args = ap.parse_args()
    {"window": cmd_window, "summary": cmd_summary}[args.cmd](args)


if __name__ == "__main__":
    main()
