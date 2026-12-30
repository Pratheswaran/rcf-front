"""Summarise a safety-monitor fault-injection campaign (run_fault_campaign.sh): table + one figure.

Per case: detected or not, as which mode, detection latency against REQ_SYS_002 (300 ms), recovery time,
false alarms before the fault, and whether the C++ node matched the Python reference on every frame. The
figure shows the active mode over the drive for every case, the fault window (grey), the 300 ms deadline
(dashed) and the detection (red).

Example (inside the dev container):
    python tools/replay/fault_campaign_summary.py --dir outputs/replay/faults --name scene-0061
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ORDER = ("cam_black", "cam_blockage", "cam_blur", "cam_glare", "cam_dropout", "cam_frozen", "radar_loss")
LABEL = {"cam_black": "Camera: black frames", "cam_blockage": "Camera: 50 % blockage", "cam_blur": "Camera: heavy blur",
         "cam_glare": "Camera: low-sun glare", "cam_dropout": "Camera: stream stops", "cam_frozen": "Camera: frozen image",
         "radar_loss": "Radar: stream stops"}
COLORS = {"NOMINAL": "#3a9a5b", "DEGRADED": "#e3b23c", "FALLBACK_RADAR": "#d9822b",
          "FALLBACK_CAMERA": "#8e5bb5", "UNAVAILABLE": "#c0392b"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default="outputs/replay/faults")
    ap.add_argument("--name", default="scene-0061")
    args = ap.parse_args()
    d = Path(args.dir)
    runs = {}
    for f in ORDER:
        p = d / f"{args.name}_{f}.json"
        if p.exists():
            runs[f] = json.loads(p.read_text())
    if not runs:
        raise SystemExit(f"no results in {d}")

    rows = []
    print(f"\nFault-injection campaign on {args.name} (fault on for 3 s; requirement REQ_SYS_002: detect within 300 ms)")
    print(f"{'case':<24}{'detected as':<17}{'latency':>9}{'  300 ms':<9}{'recovery':>10}{'  false alarms':>15}{'  C++=Python':>13}")
    for f, r in runs.items():
        x = r["fault"]
        lat = f"{x['latency_ms']:.0f} ms" if x["detected"] else "-"
        rec = f"{x['recovery_ms']:.0f} ms" if x.get("recovery_ms") is not None else "-"
        verdict = "met" if x["latency_met"] else ("MISSED" if x["detected"] else "NOT DET.")
        rows.append({"case": f, "detected": x["detected"], "mode": x["detected_mode"], "latency_ms": x["latency_ms"],
                     "latency_met": x["latency_met"], "recovery_ms": x.get("recovery_ms"),
                     "false_alarms": r["false_alarms"], "equivalent": r["equivalent"]})
        print(f"{LABEL[f]:<24}{(x['detected_mode'] or 'not detected'):<17}{lat:>9}  {verdict:<7}{rec:>10}"
              f"{r['false_alarms']:>15}{'yes' if r['equivalent'] else 'NO':>13}")
    met = sum(r["latency_met"] for r in rows)
    print(f"requirement met in {met}/{len(rows)} cases; C++ = Python in {sum(r['equivalent'] for r in rows)}/{len(rows)}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(runs)
    fig, axes = plt.subplots(n, 1, figsize=(11, 0.75 * n + 1.6), sharex=True)
    axes = [axes] if n == 1 else axes
    for ax, (f, r) in zip(axes, runs.items()):
        bar, x = r["bar"], r["fault"]
        for (t, mode), nxt in zip(bar, bar[1:] + [[bar[-1][0] + 0.083, None]]):
            ax.axvspan(t, nxt[0], color=COLORS[mode], lw=0)
        t_on, t_off = x["fault_window_s"]
        ax.axvspan(t_on, t_off, ymin=0.78, ymax=1.0, color="#333", lw=0)          # fault-on strip on top
        ax.axvline(t_on + 0.3, color="#111", ls="--", lw=1)
        if x["detected"]:
            ax.axvline(t_on + x["latency_ms"] / 1e3, color="#c0392b", lw=2)
        txt = (f"{x['latency_ms']:.0f} ms" + ("" if x["latency_met"] else "  > 300 ms")) if x["detected"] else "not detected"
        ax.text(1.005, 0.5, txt, transform=ax.transAxes, va="center", fontsize=9,
                color="#111" if x["latency_met"] else "#c0392b", fontweight="bold")
        ax.set_yticks([])
        ax.set_ylabel(LABEL[f], rotation=0, ha="right", va="center", fontsize=9)
        ax.set_xlim(t_on - 1.5, t_off + 2.5)
    axes[-1].set_xlabel("time in drive [s]   (black strip: fault on; dashed: 300 ms deadline; red: detected)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS.values()]
    fig.legend(handles, list(COLORS), ncol=5, fontsize=8, loc="lower center", frameon=False)
    fig.suptitle(f"Safety monitor fault injection on {args.name}: active mode per case", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 0.9, 1))
    out = d / f"{args.name}_fault_campaign.png"
    fig.savefig(out, dpi=120)
    (d / f"{args.name}_fault_campaign.json").write_text(json.dumps(rows, indent=1))
    print(f"figure: {out}")


if __name__ == "__main__":
    main()
