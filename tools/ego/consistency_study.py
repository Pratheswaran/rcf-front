"""Week 3, step 5: CAN-vs-radar ego-speed consistency check with injected faults (REQ_SYS_008).

Radar Doppler ego-speed is computed once per scene; faults are then injected into the wheel-speed signal:
  nominal          no fault                                   -> must NOT flag (false alarms)
  tyre +8%         wheel speed 8% too high (wrong radius)     -> must flag once the error exceeds 0.5 m/s
  slip 2.0 s       +2 m/s wheel spin for 2.0 s (ice)          -> must flag, about 1 s after onset
  slip 0.6 s       +2 m/s for 0.6 s (shorter than 1 s)        -> must NOT flag (rule says "longer than 1 s")
  frozen wheels    wheel signal stuck at its value from mid-scene -> must flag once the car speed changes

Example (inside the dev container):
    python tools/ego/consistency_study.py --version v1.0-mini
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from nuscenes.can_bus.can_bus_api import NuScenesCanBus  # noqa: E402
from nuscenes.nuscenes import NuScenes  # noqa: E402

from radar_ego_study import process_scene  # noqa: E402  (same folder)
from rcf.ego.can_signals import interp, load_scene_can, rpm_to_mps  # noqa: E402
from rcf.ego.consistency import INCONSISTENT, ConsistencyMonitor  # noqa: E402

FAULTS = ("nominal", "tyre +8%", "slip 2.0 s", "slip 0.6 s", "frozen wheels")
MUST_FLAG = {"nominal": False, "tyre +8%": None, "slip 2.0 s": True, "slip 0.6 s": False, "frozen wheels": None}
# None = flag expected only if the injected error really exceeds 0.5 m/s for > 1 s in that scene


def inject(name, t, v, t_on):
    v = v.copy()
    if name == "tyre +8%":
        v *= 1.08
    elif name == "slip 2.0 s":
        v[(t >= t_on) & (t < t_on + 2.0)] += 2.0
    elif name == "slip 0.6 s":
        v[(t >= t_on) & (t < t_on + 0.6)] += 2.0
    elif name == "frozen wheels":
        k = np.searchsorted(t, t_on)
        if k < len(v):
            v[k:] = v[k]
    return v


def run_monitor(t, v_can, v_radar):
    mon = ConsistencyMonitor()
    states = [mon.update(ti, c, None if not np.isfinite(r) else r) for ti, c, r in zip(t, v_can, v_radar)]
    return np.array(states)


def expected_flag(t, err, thr=0.5, hold=1.0):
    """Ground truth for 'None' cases: does |err| stay above thr for longer than hold somewhere?"""
    above = np.abs(err) > thr
    start = None
    for ti, a in zip(t, above):
        if a and start is None:
            start = ti
        if not a:
            start = None
        if a and ti - start > hold:
            return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataroot", default="/datasets/nuscenes")
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--outdir", default="outputs/ego")
    args = ap.parse_args()
    outdir = Path(args.outdir)
    calib = json.loads((outdir / f"can_speed_{args.version}.json").read_text())
    diag_file = outdir / f"radar_comp_diag_{args.version}.json"
    wheel_lag = json.loads(diag_file.read_text())["lag_wheels_behind_radar_s"] if diag_file.exists() else 0.0

    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    can = NuScenesCanBus(dataroot=args.dataroot)
    rows, traces, nominal_diff = {}, {}, []
    for scene in nusc.scene:
        if int(scene["name"][-4:]) in can.can_blacklist:
            continue
        sc = load_scene_can(can, scene["name"])
        res, _ = process_scene(nusc, scene, sc, 1.0, np.random.default_rng(0))
        t, v_radar = res["t"], res["vx"]
        v_wheel = interp(t + wheel_lag, sc.wheel_t, rpm_to_mps(sc.wheel_rpm[:, 2:4].mean(axis=1),
                                                                 calib["calibrated_radius_m"]))
        moving = np.nan_to_num(v_wheel) > 1.0
        nominal_diff.append(np.abs(v_wheel - v_radar)[moving & np.isfinite(v_radar)])
        t_on = t[0] + 0.5 * (t[-1] - t[0])
        rows[scene["name"]] = {}
        traces[scene["name"]] = {"t": t, "radar": v_radar}
        for f in FAULTS:
            v_can = inject(f, t, v_wheel, t_on)
            states = run_monitor(t, v_can, v_radar)
            flagged = bool((states == INCONSISTENT).any())
            t_flag = float(t[np.argmax(states == INCONSISTENT)]) if flagged else None
            exp = MUST_FLAG[f] if MUST_FLAG[f] is not None else expected_flag(t, v_can - v_radar)
            if f == "nominal":
                exp = False
            rows[scene["name"]][f] = {"flagged": flagged, "expected": exp, "correct": flagged == exp,
                                      "latency_s": (t_flag - t_on) if (flagged and f.startswith("slip")) else None,
                                      "flag_time_s": t_flag}
            traces[scene["name"]][f] = (v_can, states)

    nd = np.concatenate(nominal_diff)
    correct = {f: sum(rows[s][f]["correct"] for s in rows) for f in FAULTS}
    lat = [rows[s]["slip 2.0 s"]["latency_s"] for s in rows if rows[s]["slip 2.0 s"]["latency_s"] is not None]
    summary = {"version": args.version, "wheel_lag_vs_radar_s": wheel_lag, "scenes": len(rows),
               "nominal_speed_diff_mps": {"p50": float(np.percentile(nd, 50)), "p95": float(np.percentile(nd, 95)),
                                          "p99": float(np.percentile(nd, 99)), "max": float(nd.max())},
               "correct_per_fault": correct, "slip_latency_s": lat, "per_scene": rows}
    summary["kpi_pass"] = all(correct[f] == len(rows) for f in FAULTS)
    Path(f"{outdir}/consistency_{args.version}.json").write_text(json.dumps(summary, indent=2))

    n = summary["nominal_speed_diff_mps"]
    print(f"\nNominal |wheel - radar| speed difference while moving: median {n['p50']:.2f}, "
          f"p95 {n['p95']:.2f}, p99 {n['p99']:.2f}, max {n['max']:.2f} m/s  (threshold 0.5)")
    print(f"\n  {'scene':<12}" + "".join(f"{f:>15}" for f in FAULTS))
    for s, r in rows.items():
        cells = []
        for f in FAULTS:
            mark = "FLAG" if r[f]["flagged"] else "ok"
            cells.append(f"{mark + ('' if r[f]['correct'] else ' (X)'):>15}")
        print(f"  {s:<12}" + "".join(cells))
    print("  (X) = wrong outcome. 'tyre' and 'frozen' are expected to flag only where the injected error\n"
          "  really exceeds 0.5 m/s for > 1 s (e.g. not when parked or driving slowly).")
    print("\nCorrect outcomes per fault: " + ", ".join(f"{f} {c}/{len(rows)}" for f, c in correct.items()))
    if lat:
        print(f"Slip (2 s) detection latency: {min(lat):.2f} to {max(lat):.2f} s after onset (rule: > 1 s)")
    print(f"\nREQ_SYS_008: {'PASS' if summary['kpi_pass'] else 'FAIL'}")

    show = max(rows, key=lambda s: np.nanmean(traces[s]["radar"]))
    tr = traces[show]
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.2))
    for ax, f in zip(axes, ("slip 2.0 s", "frozen wheels")):
        v_can, states = tr[f]
        ax.plot(tr["t"], tr["radar"], "tab:blue", lw=1, label="radar Doppler speed")
        ax.plot(tr["t"], v_can, "tab:orange", lw=1, label=f"wheel speed ({f} injected)")
        bad = states == INCONSISTENT
        if bad.any():
            ax.fill_between(tr["t"], 0, 1, where=bad, transform=ax.get_xaxis_transform(), color="tab:red",
                            alpha=0.15, label="flagged INCONSISTENT")
        ax.set(title=f"{show}: {f}", xlabel="time [s]", ylabel="m/s")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{outdir}/consistency_{args.version}.png", dpi=110)
    print(f"Saved {outdir}/consistency_{args.version}.json and .png  (plotted: {show})")


if __name__ == "__main__":
    main()
