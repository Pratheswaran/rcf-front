#!/usr/bin/env python3
"""Table of the false-activation runs (FMVSS 127 S5.3 style: no automatic braking >= 0.25 g)."""
import json
import sys
from pathlib import Path

D = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/carla/false_activation")
rows = []
for f in sorted(D.glob("*kph*.json")):
    if f.stem.endswith("_timeline"):
        continue
    rep = json.loads(f.read_text())
    r = rep.get("false_activation")
    if r is None:
        continue
    spawned = (rep.get("pass_through") or rep.get("adjacent_slow") or {}).get("spawned")
    rows.append({**r, "run": f.stem, "objects_spawned": spawned})
print(f"{'run':<40}{'objs':>5}{'test kph':>9}{'passed':>7}{'max AEB':>15}{'peak req':>9}{'peak decel':>11}{'result':>8}")
for x in rows:
    print(f"{x['run']:<40}{str(x['objects_spawned']):>5}{str(x['test_speed_kph_at_30m']):>9}{str(x['objects_passed']):>7}"
          f"{x['max_aeb_state']:>15}{x['peak_requested_decel_mps2']:>9}{x['peak_model_decel_mps2']:>11}"
          f"{'PASS' if x['pass_s5_3_style'] else 'FAIL':>8}")
    if x.get("first_fcw"):
        print(f"{'':<4}first FCW: {x['first_fcw']}")
        print(f"{'':<4}at first FCW: {x.get('at_first_fcw')}")
Path(f"{D}_summary.json").write_text(json.dumps(rows, indent=2))
