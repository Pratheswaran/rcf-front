#!/usr/bin/env python3
"""Before/after chart of the stopped-lead sweep: fixed-TTC staging vs TTC + required-decel staging (ADR-0021)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

before = json.loads(Path("outputs/carla/sweep_summary.json").read_text())
after = json.loads(Path("outputs/carla/sweep_req_summary.json").read_text())
cols = {"nominal": "#2a6fdb", "slow": "#e67e22", "weak": "#c0392b"}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
for var in ("nominal", "slow", "weak"):
    for rows, ls, tag in ((before, ":", "before"), (after, "-", "after")):
        R = sorted((x for x in rows if x["variant"] == var), key=lambda x: x["target_kph"])
        a1.plot([x["target_kph"] for x in R], [0 if x["collision"] else x["gap_m"] for x in R], ls, marker="o",
                color=cols[var], alpha=1.0 if tag == "after" else 0.6, label=f"{var}, {tag}")
        a2.plot([x["target_kph"] for x in R], [x["impact_kph"] or 0 for x in R], ls, marker="o",
                color=cols[var], alpha=1.0 if tag == "after" else 0.6, label=f"{var}, {tag}")
a1.axhline(1.0, color="#555", lw=1, ls="--")
a1.text(21, 1.25, "REQ_SYS_018: stop at least 1.0 m short", fontsize=8, color="#555")
a1.set(xlabel="test speed (km/h)", ylabel="stopping gap (m), 0 = collision", title="Margin")
a2.set(xlabel="test speed (km/h)", ylabel="impact speed (km/h), 0 = avoided", title="Collision severity")
for ax in (a1, a2):
    ax.axvspan(70, 82, color="#f2f2f2", zorder=0)
    ax.text(71, ax.get_ylim()[1] * 0.9, "outside ODD\n(> 70 km/h)", fontsize=7, color="#777")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
a1.legend(fontsize=7, frameon=False, ncol=2, loc="upper left")
fig.suptitle("Stopped lead vehicle, object-level SIL in CARLA: before (dotted, fixed TTC) vs after "
             "(solid, + required deceleration)", fontsize=10.5)
fig.tight_layout()
fig.savefig("outputs/carla/sweep_before_after.png", dpi=140)
print("saved outputs/carla/sweep_before_after.png")
