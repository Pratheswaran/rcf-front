#!/usr/bin/env python3
"""Print the result of a stopped-lead scenario run and draw its timeline (speed, gap, AEB stage, deceleration)."""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="outputs/carla/stopped_lead_50kph.json")
    a = ap.parse_args()
    run = Path(a.run)
    rep = json.loads(run.read_text())
    tl = json.loads(run.with_name(run.stem + "_timeline.json").read_text())
    res = rep.get("stopped_lead", {})
    print(json.dumps({"collision_count": rep.get("collision_count"), "collisions": rep.get("collisions"),
                      "stopped_lead": res}, indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t0 = tl[0]["t"]
    t = [r["t"] - t0 for r in tl]
    fig, ax = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    ax[0].plot(t, [r["v"] * 3.6 for r in tl], color="#2a6fdb", label="actual (CARLA)")
    vm = [(tt, r["v_model"] * 3.6) for tt, r in zip(t, tl) if r.get("v_model") is not None]
    if vm:
        ax[0].plot([x[0] for x in vm], [x[1] for x in vm], color="#2ca02c", lw=2, ls=":", label="brake model speed")
        ax[0].legend(fontsize=8, frameon=False, loc="lower left")
    ax[0].set_ylabel("ego speed (km/h)")
    gaps = [(tt, r["gap"]) for tt, r in zip(t, tl) if r["gap"] is not None]
    ax[1].plot([g[0] for g in gaps], [g[1] for g in gaps], color="#444")
    ax[1].axhline(0, color="#c0392b", lw=1)
    ax[1].set_ylabel("gap to stopped car (m)")
    ax[1].set_ylim(-2, min(60, max(g[1] for g in gaps) + 5))
    ax[2].plot(t, [r["a_req"] for r in tl], color="#e67e22", label="AEB requested")
    if "a_model" in tl[0]:
        ax[2].plot(t, [r["a_model"] for r in tl], color="#2ca02c", lw=2, ls=":", label="brake model (ADR-0020)")
    ax[2].plot(t, [r["a_meas"] for r in tl], color="#2a6fdb", lw=1, label="achieved (CARLA)")
    ax[2].set_ylabel("deceleration (m/s²)")
    ax[2].set_xlabel("sim time (s)")
    ax[2].legend(fontsize=8, frameon=False)
    colors = {2: "#f1c40f", 3: "#e67e22", 4: "#c0392b"}
    names = {2: "FCW", 3: "partial brake", 4: "full brake"}
    for code in (2, 3, 4):
        k = next((i for i, r in enumerate(tl) if r["state"] >= code), None)
        if k is not None:
            for x in ax:
                x.axvline(t[k], color=colors[code], ls="--", lw=1)
            ax[0].text(t[k], ax[0].get_ylim()[1] * 0.95, " " + names[code], color=colors[code], fontsize=8, va="top")
    title = (f"Stopped lead vehicle at {res.get('target_speed_mps', 0) * 3.6:.0f} km/h (object level): "
             + ("COLLISION" if res.get("collision") else f"stopped {res.get('final_gap_m', 0):.1f} m short"))
    fig.suptitle(title, fontsize=11)
    for x in ax:
        for s in ("top", "right"):
            x.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(run.with_suffix(".png"), dpi=140)
    print(f"saved {run.with_suffix('.png')}")


if __name__ == "__main__":
    main()
