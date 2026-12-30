#!/usr/bin/env python3
"""Print CARLA's measured brake map and draw deceleration vs speed per pedal position."""
import json
from pathlib import Path

rep = json.loads(Path("outputs/carla/brake_map.json").read_text())
cycles = json.loads(Path("outputs/carla/brake_map_samples.json").read_text())
print(f"{'pedal':>6}{'v0':>7}{'overshoot':>10}{'8-14 m/s':>10}{'3-8':>7}{'<3':>7}{'peak':>7}{'stop m':>8}")
for r in rep["brake_map"]:
    print(f"{r['pedal']:>6}{r['v0_mps']:>7}{r['speed_overshoot_mps']:>10}{str(r['decel_mps2_at_8_14']):>10}"
          f"{str(r['at_3_8']):>7}{str(r['below_3']):>7}{r['peak_decel_mps2']:>7}{r['stop_distance_m']:>8}")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(8, 5))
for c, col in zip(cycles, ("#9ecae1", "#6baed6", "#3182bd", "#08519c", "#08306b")):
    S = list(zip(*c["samples"]))
    ax.plot(S[0], S[1], color=col, lw=1.5, label=f"pedal {c['pedal']:.0%}")
ax.axhline(9.5, color="#c0392b", ls="--", lw=1)
ax.text(0.2, 9.8, "about the dry-asphalt tyre limit (~1 g)", color="#c0392b", fontsize=8)
ax.invert_xaxis()
ax.set(xlabel="speed (m/s), braking from right to left", ylabel="deceleration (m/s²)",
       title="CARLA Lincoln MKZ: measured deceleration per brake-pedal position")
ax.legend(fontsize=8, frameon=False)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
fig.tight_layout(); fig.savefig("outputs/carla/brake_map.png", dpi=140)
print("saved outputs/carla/brake_map.png")
