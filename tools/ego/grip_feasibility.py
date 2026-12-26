"""Feasibility test: can passive CAN signals reveal road grip? (decides whether the grip feature is built)

For every trainval scene with CAN data: driven (front) vs free-rolling (rear) wheel slip against motor
torque on straight, steady, unbraked driving -> slip slope C (torque per % slip) per scene.
Then: does C come out lower in scenes whose description mentions rain (wet road) than in dry scenes,
within the same vehicle? Night vs day (dry) is the negative control: darkness should NOT change grip.

GO criteria, fixed before looking at the result:
  signal:  >= 30% of moving scenes give a valid fit, median R^2 of those >= 0.2,
           and >= 80% of fits have the physical sign (more torque -> more slip, C > 0)
  grip:    within at least one vehicle, rain C < dry C, one-sided Mann-Whitney p < 0.05
  control: night vs day (dry) NOT significant (p >= 0.05)

Example (inside the dev container, CPU only):
    python tools/ego/grip_feasibility.py --version v1.0-trainval
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from nuscenes.can_bus.can_bus_api import NuScenesCanBus  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

from rcf.ego.can_signals import interp, rpm_to_mps  # noqa: E402
from rcf.ego.grip import fit_slip_slope, moving_average, radius_ratio, slip  # noqa: E402

SMOOTH = 50  # samples at 100 Hz = 0.5 s


def arr(msgs, key):
    return np.array([m[key] for m in msgs], dtype=np.float64)


def analyse_scene(can, name, radius):
    zoe = can.get_messages(name, "zoe_veh_info", print_warnings=False)
    pose = can.get_messages(name, "pose", print_warnings=False)
    if len(zoe) < 500 or len(pose) < 100:
        return None, None
    t = (arr(zoe, "utime") - zoe[0]["utime"]) * 1e-6
    vf = rpm_to_mps(moving_average((arr(zoe, "FL_wheel_speed") + arr(zoe, "FR_wheel_speed")) / 2, SMOOTH), radius)
    vr = rpm_to_mps(moving_average((arr(zoe, "RL_wheel_speed") + arr(zoe, "RR_wheel_speed")) / 2, SMOOTH), radius)
    torque_raw = arr(zoe, "meanEffTorque")
    tp = (arr(pose, "utime") - zoe[0]["utime"]) * 1e-6
    yaw = interp(t, tp, np.array([p["rotation_rate"][2] for p in pose]))
    brake = np.zeros_like(t)
    try:
        vm = can.get_messages(name, "vehicle_monitor", print_warnings=False)
        tv = (arr(vm, "utime") - zoe[0]["utime"]) * 1e-6
        idx = np.clip(np.searchsorted(tv, t) - 1, 0, len(tv) - 1)
        brake = arr(vm, "brake")[idx]
    except Exception:
        pass
    return dict(t=t, vf=vf, vr=vr, torque_raw=torque_raw, yaw=yaw, brake=brake), (vr < 0.2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataroot", default="/datasets/nuscenes")
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--outdir", default="outputs/ego")
    args = ap.parse_args()
    root, outdir = Path(args.dataroot), Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    calib = outdir / "can_speed_v1.0-mini.json"
    radius = json.loads(calib.read_text())["calibrated_radius_m"] if calib.exists() else 0.302
    scenes = json.loads((root / args.version / "scene.json").read_text())
    logs = {l["token"]: l for l in json.loads((root / args.version / "log.json").read_text())}
    can = NuScenesCanBus(dataroot=str(root))

    # pass 1: load signals and find the torque zero (the field may carry a +400 N m offset)
    data, standstill = {}, []
    for s in scenes:
        if int(s["name"][-4:]) in can.can_blacklist:
            continue
        d, still = analyse_scene(can, s["name"], radius)
        if d is None:
            continue
        data[s["name"]] = (s, d)
        standstill.append(d["torque_raw"][still])
    nonempty = [x for x in standstill if len(x)]
    if nonempty:
        st = np.concatenate(nonempty)
    else:  # no standstill in any scene: fall back to all torque samples
        st = np.concatenate([d["torque_raw"] for _, d in data.values()]) if data else np.zeros(1)
    offset = 400.0 if np.median(st) > 200 else 0.0
    print(f"{len(data)} scenes with CAN data; torque at standstill: median {np.median(st):.1f} -> offset {offset:.0f}")

    rows = []
    for name, (s, d) in data.items():
        torque = moving_average(d["torque_raw"] - offset, SMOOTH)
        base = (d["vr"] > 5.0) & (np.abs(np.degrees(d["yaw"])) < 2.0) & (d["brake"] <= 0)
        k = radius_ratio(d["vf"], d["vr"], torque, base)
        desc = s["description"].lower()
        log = logs[s["log_token"]]
        row = {"scene": name, "vehicle": log["vehicle"], "location": log["location"], "description": s["description"],
               "rain": "rain" in desc, "night": "night" in desc, "moving_samples": int(base.sum()),
               "radius_ratio": k}
        if np.isfinite(k):
            fit = fit_slip_slope(slip(d["vf"], d["vr"], k), torque, base)
            if fit is not None:
                row.update(slope=fit.slope_nm_per_pct, r2=fit.r2, n=fit.n, torque_span=fit.torque_span)
        rows.append(row)

    moving = [r for r in rows if r["moving_samples"] >= 200]
    fits = [r for r in moving if "slope" in r]
    phys = [r for r in fits if 0 < r["slope"] < 1e4]
    med_r2 = float(np.median([r["r2"] for r in fits])) if fits else float("nan")
    signal_go = len(fits) >= 0.3 * max(1, len(moving)) and med_r2 >= 0.2 and len(phys) >= 0.8 * max(1, len(fits))

    def compare(a, b):
        a, b = [r["slope"] for r in a], [r["slope"] for r in b]
        if len(a) < 3 or len(b) < 3:
            return None
        p = mannwhitneyu(a, b, alternative="less").pvalue
        return {"n_a": len(a), "n_b": len(b), "median_a": float(np.median(a)), "median_b": float(np.median(b)),
                "p_one_sided": float(p)}

    good = [r for r in phys if r["r2"] >= 0.1]
    results = {}
    for veh in sorted({r["vehicle"] for r in good}):
        g = [r for r in good if r["vehicle"] == veh]
        results[veh] = {
            "rain_vs_dry": compare([r for r in g if r["rain"]], [r for r in g if not r["rain"]]),
            "night_vs_day_dry": compare([r for r in g if r["night"] and not r["rain"]],
                                        [r for r in g if not r["night"] and not r["rain"]])}
    grip_go = any(v["rain_vs_dry"] and v["rain_vs_dry"]["p_one_sided"] < 0.05 for v in results.values())
    control_ok = all(not v["night_vs_day_dry"] or v["night_vs_day_dry"]["p_one_sided"] >= 0.05
                     for v in results.values())
    summary = {"version": args.version, "radius_m": radius, "torque_offset": offset, "scenes": len(rows),
               "moving_scenes": len(moving), "valid_fits": len(fits), "physical_sign": len(phys),
               "median_r2": med_r2, "signal_go": bool(signal_go), "per_vehicle": results, "grip_go": bool(grip_go),
               "control_ok": bool(control_ok), "per_scene": rows}
    (outdir / f"grip_feasibility_{args.version}.json").write_text(json.dumps(summary, indent=2))

    print(f"\nSignal: {len(fits)}/{len(moving)} moving scenes with a valid fit, median R^2 {med_r2:.2f}, "
          f"physical sign {len(phys)}/{len(fits)}  ->  {'GO' if signal_go else 'NO-GO'}")
    for veh, v in results.items():
        for label, key in (("rain vs dry", "rain_vs_dry"), ("night vs day (dry, control)", "night_vs_day_dry")):
            c = v[key]
            if c:
                print(f"  {veh}: {label:<28} median C {c['median_a']:.0f} vs {c['median_b']:.0f} N m/%  "
                      f"(n={c['n_a']}/{c['n_b']}), one-sided p = {c['p_one_sided']:.3f}")
            else:
                print(f"  {veh}: {label:<28} not enough scenes")
    print(f"Grip (rain < dry, p < 0.05 in a vehicle): {'GO' if grip_go else 'NO-GO'};  "
          f"night control not significant: {'OK' if control_ok else 'FAILED'}")

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    for cond, col, lab in ((lambda r: not r["rain"], "tab:blue", "dry"), (lambda r: r["rain"], "tab:red", "rain")):
        ex = [r for r in good if cond(r)]
        if ex:
            best = max(ex, key=lambda r: r["r2"])
            s, d = data[best["scene"]]
            torque = moving_average(d["torque_raw"] - offset, SMOOTH)
            base = (d["vr"] > 5.0) & (np.abs(np.degrees(d["yaw"])) < 2.0) & (d["brake"] <= 0)
            sl = slip(d["vf"], d["vr"], best["radius_ratio"]) * 100
            axes[0].scatter(torque[base][::5], sl[base][::5], s=3, alpha=0.4, color=col,
                            label=f"{lab}: {best['scene']} (C={best['slope']:.0f}, R²={best['r2']:.2f})")
    axes[0].set(title="driven-wheel slip vs motor torque (best example scenes)", xlabel="motor torque [N m]",
                ylabel="slip [%]")
    axes[0].legend(fontsize=7)
    groups, labels = [], []
    for veh in sorted(results):
        for lab, f in (("dry", lambda r: not r["rain"]), ("rain", lambda r: r["rain"])):
            vals = [r["slope"] for r in good if r["vehicle"] == veh and f(r)]
            if vals:
                groups.append(vals)
                labels.append(f"{veh}\n{lab} (n={len(vals)})")
    if groups:
        axes[1].boxplot(groups, tick_labels=labels, showfliers=False)
    axes[1].set(title="slip slope C per scene (higher = more grip)", ylabel="N m per % slip")
    axes[2].hist([r["r2"] for r in fits], bins=30, color="gray")
    axes[2].set(title="fit quality per scene", xlabel="R²", ylabel="scenes")
    fig.tight_layout()
    fig.savefig(outdir / f"grip_feasibility_{args.version}.png", dpi=110)
    print(f"Saved {outdir}/grip_feasibility_{args.version}.json and .png")


if __name__ == "__main__":
    main()
