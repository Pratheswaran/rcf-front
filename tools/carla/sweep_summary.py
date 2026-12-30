#!/usr/bin/env python3
"""Summarise the stopped-lead sweep: stopping gap or impact speed vs test speed per brake-model variant."""
import json
import sys
from pathlib import Path

D = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/carla/sweep")
STAGING = "TTC + required-decel staging" if D.name.endswith("req") else "fixed-TTC staging"

rows = []
for f in sorted(D.glob("*_*kph.json")):
    rep = json.loads(f.read_text())
    r = rep.get("stopped_lead")
    if not r:
        continue
    var = f.stem.rsplit("_", 1)[0]
    rows.append({"variant": var, "target_kph": round(r["target_speed_mps"] * 3.6),
                 "test_kph": r.get("test_speed_at_fcw_kph"), "in_tol": r.get("test_speed_within_fmvss127_tolerance_1p6kph"),
                 "collision": r["collision"],
                 "impact_kph": None if r["impact_speed_mps"] is None else round(r["impact_speed_mps"] * 3.6, 1),
                 "gap_m": r["final_gap_m"], "full_gap_m": (r.get("full_brake") or {}).get("gap_m"),
                 "full_speed_kph": None if not r.get("full_brake") else round(r["full_brake"]["speed_mps"] * 3.6, 1),
                 "speed_err_max": (r.get("actual_vs_model_speed_abs_err_mps_median_max") or [None, None])[1]})
rows.sort(key=lambda x: (x["variant"], x["target_kph"]))
print(f"{'variant':<9}{'target':>7}{'test':>7}{'tol':>5}{'result':>24}{'full@gap':>10}{'full@kph':>10}{'v err':>7}")
for x in rows:
    res = f"COLLISION {x['impact_kph']} km/h" if x["collision"] else f"stopped {x['gap_m']:.2f} m short"
    print(f"{x['variant']:<9}{x['target_kph']:>7}{str(x['test_kph']):>7}{'ok' if x['in_tol'] else 'NO':>5}{res:>24}"
          f"{str(x['full_gap_m']):>10}{str(x['full_speed_kph']):>10}{str(x['speed_err_max']):>7}")
Path(f"{D}_summary.json").write_text(json.dumps(rows, indent=2))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
cols = {"nominal": "#2a6fdb", "slow": "#e67e22", "weak": "#c0392b"}
labels = {"nominal": "nominal (0.2 s, 9.5 m/s²)", "slow": "slow build-up (0.3 s, 9.5 m/s²)",
          "weak": "weak brake (0.2 s, 8.0 m/s²)"}
for var in ("nominal", "slow", "weak"):
    R = [x for x in rows if x["variant"] == var]
    if not R:
        continue
    a1.plot([x["target_kph"] for x in R], [0 if x["collision"] else x["gap_m"] for x in R], "o-",
            color=cols[var], label=labels[var])
    a2.plot([x["target_kph"] for x in R], [x["impact_kph"] or 0 for x in R], "o-", color=cols[var], label=labels[var])
a1.set(xlabel="test speed (km/h)", ylabel="stopping gap to the stopped car (m)", title="Margin (0 = collision)")
a2.set(xlabel="test speed (km/h)", ylabel="impact speed (km/h)", title="Collision severity (0 = avoided)")
for ax in (a1, a2):
    ax.axvspan(10, 80, color="#eee", zorder=0)
    ax.text(12, ax.get_ylim()[1] * 0.92, "FMVSS 127: no collision required", fontsize=8, color="#777")
    ax.legend(fontsize=8, frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.suptitle(f"Demo AEB, stopped lead vehicle, object-level SIL in CARLA ({STAGING})", fontsize=11)
fig.tight_layout(); fig.savefig(f"{D}_summary.png", dpi=140)
print(f"saved {D}_summary.png")
