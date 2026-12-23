"""Week 3, step 3: radar-only ego-velocity (Doppler + RANSAC), lever-arm check, compensation KPI.

No parameters are fitted here (pure physics + the dataset's sensor calibration), so every scene is a test scene.
  - speed from radar vs localisation reference and vs wheels (wheel calibration from step 1, if present)
  - lateral velocity at the rear axle with and without lever-arm correction (should be ~0 when corrected)
  - our Doppler compensation vs the dataset's compensated velocities (REQ_SYS_005: <= 0.1 m/s)

Example (inside the dev container):
    python tools/ego/radar_ego_study.py --version v1.0-mini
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
from nuscenes.utils.data_classes import RadarPointCloud  # noqa: E402
from pyquaternion import Quaternion  # noqa: E402

from rcf.ego.can_signals import interp, load_scene_can, rpm_to_mps  # noqa: E402
from rcf.ego.radar_ego import (  # noqa: E402
    compensate_radial, radial_geometry, ransac_sensor_velocity, sensor_to_ego_velocity,
)

X, Y, VX, VY, VXC, VYC = 0, 1, 6, 7, 8, 9  # RADAR_FIELDS indices


def radar_chain(nusc, scene):
    sd = nusc.get("sample_data", nusc.get("sample", scene["first_sample_token"])["data"]["RADAR_FRONT"])
    while sd["prev"]:
        sd = nusc.get("sample_data", sd["prev"])
    while sd:
        yield sd
        sd = nusc.get("sample_data", sd["next"]) if sd["next"] else None


def process_scene(nusc, scene, sc, sign, rng):
    out = {k: [] for k in ("t", "vx", "vy", "vy_raw", "yaw", "inliers", "n")}
    comp_diff = []
    for sd in radar_chain(nusc, scene):
        cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
        R2 = Quaternion(cs["rotation"]).rotation_matrix[:2, :2]
        mount = np.array(cs["translation"][:2])
        p = RadarPointCloud.from_file(str(Path(nusc.dataroot) / sd["filename"])).points.T
        t = (sd["timestamp"] - sc.t0_us) * 1e-6
        u, vr = radial_geometry(p[:, X], p[:, Y], p[:, VX], p[:, VY])
        vr = sign * vr
        v_s, inl = ransac_sensor_velocity(u, vr, rng=rng)
        yaw = float(interp(np.array([t]), sc.pose_t, sc.pose_yaw_rate)[0])
        out["t"].append(t)
        out["n"].append(len(vr))
        out["yaw"].append(yaw)
        if v_s is None:
            for k in ("vx", "vy", "vy_raw"):
                out[k].append(np.nan)
            out["inliers"].append(0)
            continue
        v_axes = R2 @ v_s
        v_ego = sensor_to_ego_velocity(v_axes, mount, yaw)
        out["vx"].append(v_ego[0])
        out["vy"].append(v_ego[1])
        out["vy_raw"].append(v_axes[1])
        out["inliers"].append(int(inl.sum()))
        _, vr_ds = radial_geometry(p[:, X], p[:, Y], p[:, VXC], p[:, VYC])  # dataset's compensated radial vel.
        comp_diff.append(compensate_radial(u, vr, v_s) - sign * vr_ds)
    return {k: np.array(v) for k, v in out.items()}, np.concatenate(comp_diff) if comp_diff else np.zeros(0)


def rmse(a, b, m):
    ok = m & np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[ok] - b[ok]) ** 2))) if ok.any() else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataroot", default="/datasets/nuscenes")
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--outdir", default="outputs/ego")
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    calib_file = outdir / f"can_speed_{args.version}.json"
    calib = json.loads(calib_file.read_text()) if calib_file.exists() else None

    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    can = NuScenesCanBus(dataroot=args.dataroot)
    scenes = [s for s in nusc.scene if int(s["name"][-4:]) not in can.can_blacklist]
    cans = {s["name"]: load_scene_can(can, s["name"]) for s in scenes}

    # sign convention check on the scene with the highest mean speed: forward driving must give v_x > 0
    probe = max(scenes, key=lambda s: np.nanmean(cans[s["name"]].pose_vel[:, 0]))
    res, _ = process_scene(nusc, probe, cans[probe["name"]], 1.0, np.random.default_rng(0))
    sign = 1.0 if np.nanmedian(res["vx"]) > 0 else -1.0

    pooled = {k: [] for k in ("radar", "wheel", "ref", "yaw", "vy", "vy_raw", "valid")}
    comp_all, rows, traces = [], {}, {}
    for s in scenes:
        sc = cans[s["name"]]
        res, comp = process_scene(nusc, s, sc, sign, np.random.default_rng(0))
        ref = interp(res["t"], sc.pose_t, sc.pose_vel[:, 0])
        wheel = (interp(res["t"], sc.wheel_t - calib["wheel_msg_delay_s"],
                        rpm_to_mps(sc.wheel_rpm[:, 2:4].mean(axis=1), calib["calibrated_radius_m"]))
                 if calib else np.full(len(ref), np.nan))
        moving = ref > 1.0
        valid = np.isfinite(res["vx"])
        rows[s["name"]] = {"scans": len(ref), "valid_ratio": float(valid[moving].mean()) if moving.any() else None,
                           "mean_inliers": float(np.mean(res["inliers"][valid])) if valid.any() else 0,
                           "rmse_radar": rmse(res["vx"], ref, moving), "rmse_wheel": rmse(wheel, ref, moving),
                           "comp_rmse": float(np.sqrt(np.mean(comp ** 2))) if comp.size else None}
        traces[s["name"]] = dict(res=res, ref=ref, wheel=wheel)
        for k, v in (("radar", res["vx"]), ("wheel", wheel), ("ref", ref), ("yaw", res["yaw"]),
                     ("vy", res["vy"]), ("vy_raw", res["vy_raw"]), ("valid", valid)):
            pooled[k].append(v)
        comp_all.append(comp)

    P = {k: np.concatenate(v) for k, v in pooled.items()}
    comp_all = np.concatenate(comp_all)
    moving = P["ref"] > 1.0
    turning = moving & (np.abs(np.degrees(P["yaw"])) > 10)
    straight = moving & (np.abs(np.degrees(P["yaw"])) < 3)
    summary = {
        "version": args.version, "doppler_sign": sign,
        "valid_scan_ratio_moving": float(P["valid"][moving].mean()),
        "speed_rmse_mps": {
            "radar_all": rmse(P["radar"], P["ref"], moving), "wheel_all": rmse(P["wheel"], P["ref"], moving),
            "radar_turning": rmse(P["radar"], P["ref"], turning), "wheel_turning": rmse(P["wheel"], P["ref"], turning),
            "radar_straight": rmse(P["radar"], P["ref"], straight),
            "wheel_straight": rmse(P["wheel"], P["ref"], straight),
            "radar_vs_wheel_turning": rmse(P["radar"], P["wheel"], turning)},
        "lateral_velocity_rms_turning_mps": {
            "sensor_raw": rmse(P["vy_raw"], np.zeros_like(P["vy_raw"]), turning),
            "lever_arm_corrected": rmse(P["vy"], np.zeros_like(P["vy"]), turning)},
        "compensation_rmse_vs_dataset_mps": float(np.sqrt(np.mean(comp_all ** 2))),
        "kpi_req_sys_005_mps": 0.1, "per_scene": rows}
    summary["kpi_req_sys_005_pass"] = summary["compensation_rmse_vs_dataset_mps"] <= 0.1
    Path(f"{outdir}/radar_ego_{args.version}.json").write_text(json.dumps(summary, indent=2))

    sr = summary["speed_rmse_mps"]
    lat = summary["lateral_velocity_rms_turning_mps"]
    print(f"\nDoppler sign convention: {sign:+.0f}   valid radar fits while moving: "
          f"{summary['valid_scan_ratio_moving']:.0%}")
    print(f"\n  {'scene':<12}{'scans':>6}{'valid':>7}{'inliers':>9}{'RMSE radar':>12}{'RMSE wheel':>12}{'comp RMSE':>11}")
    for n, r in rows.items():
        vr = "-" if r["valid_ratio"] is None else f"{r['valid_ratio']:.0%}"
        print(f"  {n:<12}{r['scans']:>6}{vr:>7}{r['mean_inliers']:>9.0f}{r['rmse_radar']:>12.3f}"
              f"{r['rmse_wheel']:>12.3f}{r['comp_rmse'] if r['comp_rmse'] is not None else float('nan'):>11.3f}")
    print(f"\nSpeed RMSE vs reference [m/s]      radar   wheels")
    print(f"  all moving                      {sr['radar_all']:>7.3f}{sr['wheel_all']:>9.3f}")
    print(f"  straight (|yaw| < 3 deg/s)      {sr['radar_straight']:>7.3f}{sr['wheel_straight']:>9.3f}")
    print(f"  turning  (|yaw| > 10 deg/s)     {sr['radar_turning']:>7.3f}{sr['wheel_turning']:>9.3f}")
    print(f"  radar vs wheels while turning: {sr['radar_vs_wheel_turning']:.3f}")
    print(f"\nLateral velocity at the rear axle while turning (should be ~0):")
    print(f"  without lever-arm correction: {lat['sensor_raw']:.3f} m/s   with correction: {lat['lever_arm_corrected']:.3f} m/s")
    print(f"\nDoppler compensation vs dataset: RMSE {summary['compensation_rmse_vs_dataset_mps']:.3f} m/s  ->  "
          f"REQ_SYS_005 (<= 0.1 m/s): {'PASS' if summary['kpi_req_sys_005_pass'] else 'FAIL'}")

    show = "scene-0916" if "scene-0916" in traces else next(iter(traces))
    tr = traces[show]
    r = tr["res"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4))
    axes[0].plot(r["t"], tr["ref"], "k", lw=2, label="reference")
    axes[0].plot(r["t"], tr["wheel"], "tab:orange", lw=1, label="wheels")
    axes[0].plot(r["t"], r["vx"], "tab:blue", marker=".", ms=3, lw=0.8, label="radar Doppler")
    axes[0].set(title=f"{show}: speed", xlabel="time [s]", ylabel="m/s")
    axes[0].legend(fontsize=8)
    mount_x = nusc.get("calibrated_sensor", next(radar_chain(nusc, next(s for s in scenes if s["name"] == show)))
                       ["calibrated_sensor_token"])["translation"][0]
    axes[1].plot(r["t"], r["vy_raw"], "tab:red", lw=1, label="radar sensor lateral velocity")
    axes[1].plot(r["t"], r["yaw"] * mount_x, "k--", lw=1, label=f"yaw rate x {mount_x:.2f} m (lever arm)")
    axes[1].plot(r["t"], r["vy"], "tab:green", lw=1, label="after lever-arm correction")
    axes[1].set(title="lateral velocity", xlabel="time [s]", ylabel="m/s")
    axes[1].legend(fontsize=8)
    axes[2].hist(np.clip(comp_all, -0.5, 0.5), bins=80, color="tab:blue")
    axes[2].set(title="our compensation - dataset compensation (all scenes)", xlabel="m/s", ylabel="points")
    fig.tight_layout()
    fig.savefig(f"{outdir}/radar_ego_{args.version}.png", dpi=110)
    print(f"\nSaved {outdir}/radar_ego_{args.version}.json and .png  (plotted: {show})")


if __name__ == "__main__":
    main()
