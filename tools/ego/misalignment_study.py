"""Week 3, step 4: radar yaw-misalignment detection with injected mounting errors (REQ_SYS_007).

For each scene with enough driving, the front-radar data is replayed with software-injected yaw offsets
(0, +/-0.5, +/-1, +/-2, +/-3 deg). Each scan's Doppler sensor velocity is compared with the velocity
predicted from wheel speed + IMU yaw rate + lever arm. The 0-deg run gives the residual misalignment of
the dataset calibration (baseline); errors are reported relative to it.
KPI: REQ_SYS_007 asks for <= 0.3 deg error within 30 s of driving for offsets up to +/-3 deg.

Example (inside the dev container):
    python tools/ego/misalignment_study.py --version v1.0-mini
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

from radar_ego_study import VX, VY, X, Y, radar_chain  # noqa: E402  (same folder)
from rcf.ego.can_signals import interp, load_scene_can, rpm_to_mps  # noqa: E402
from rcf.ego.misalignment import (  # noqa: E402
    MisalignmentEstimator, expected_sensor_velocity, inject_misalignment, scan_angle,
)
from rcf.ego.radar_ego import radial_geometry, ransac_sensor_velocity  # noqa: E402

OFFSETS_DEG = (0.0, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 3.0, -3.0)
TOL_DEG = 0.3


def load_scans(nusc, scene, sc, calib, imu_sign):
    """Radar points + vehicle signals for every scan of a scene."""
    wheel = rpm_to_mps(sc.wheel_rpm[:, 2:4].mean(axis=1), calib["calibrated_radius_m"])
    scans = []
    for sd in radar_chain(nusc, scene):
        cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
        p = RadarPointCloud.from_file(str(Path(nusc.dataroot) / sd["filename"])).points.T
        t = (sd["timestamp"] - sc.t0_us) * 1e-6
        scans.append(dict(
            t=t, p=p, R2=Quaternion(cs["rotation"]).rotation_matrix[:2, :2], mount=np.array(cs["translation"][:2]),
            v=float(interp(np.array([t]), sc.wheel_t - calib["wheel_msg_delay_s"], wheel)[0]),
            w=imu_sign * float(interp(np.array([t]), sc.imu_t, sc.imu_yaw_rate)[0])))
    return scans


def run(scans, offset_rad, seed=0):
    rng = np.random.default_rng(seed)
    est = MisalignmentEstimator()
    t0 = scans[0]["t"]
    hist_t, hist_est, used_t = [], [], []
    for s in scans:
        p = s["p"]
        x, y, vx, vy = inject_misalignment(p[:, X], p[:, Y], p[:, VX], p[:, VY], offset_rad)
        u, vr = radial_geometry(x, y, vx, vy)
        v_meas, _ = ransac_sensor_velocity(u, vr, rng=rng)
        if v_meas is None or not np.isfinite(s["v"]):
            continue
        v_exp = expected_sensor_velocity(s["v"], s["w"], s["mount"], s["R2"])
        if est.update(scan_angle(v_exp, v_meas), s["v"], s["w"]):
            used_t.append(s["t"] - t0)
        hist_t.append(s["t"] - t0)
        hist_est.append(est.estimate())
    return np.array(hist_t), np.array(hist_est), est.count, len(used_t)


def convergence_time(t, est_deg, target_deg, tol=TOL_DEG):
    """First time after which the estimate stays within tol of the target (nan if never)."""
    ok = np.isfinite(est_deg) & (np.abs(est_deg - target_deg) <= tol)
    if not ok.any() or not ok[-1]:
        return float("nan")
    bad = np.where(~ok)[0]
    return float(t[bad[-1] + 1]) if bad.size else float(t[0])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataroot", default="/datasets/nuscenes")
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--outdir", default="outputs/ego")
    ap.add_argument("--min-used-scans", type=int, default=40, help="skip scenes with less usable driving")
    args = ap.parse_args()
    outdir = Path(args.outdir)
    calib = json.loads((outdir / f"can_speed_{args.version}.json").read_text())
    ekf_file = outdir / f"ekf_{args.version}.json"
    imu_sign = 1.0 if not ekf_file.exists() or json.loads(ekf_file.read_text())["imu_gain_vs_reference"] >= 0 else -1.0

    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    can = NuScenesCanBus(dataroot=args.dataroot)
    results, curves, skipped = {}, {}, []
    for scene in nusc.scene:
        if int(scene["name"][-4:]) in can.can_blacklist:
            continue
        scans = load_scans(nusc, scene, load_scene_can(can, scene["name"]), calib, imu_sign)
        t, e, n_used, _ = run(scans, 0.0)
        if n_used < args.min_used_scans:
            skipped.append(f"{scene['name']} ({n_used} usable scans)")
            continue
        base = float(np.degrees(e[-1]))
        res = {"baseline_deg": base, "usable_scans": n_used, "duration_s": float(t[-1]), "offsets": {}}
        curves[scene["name"]] = {}
        for off in OFFSETS_DEG:
            t, e, _, _ = run(scans, np.radians(off))
            e_deg = np.degrees(e) - base  # relative to the dataset calibration's own residual
            res["offsets"][str(off)] = {"final_error_deg": float(e_deg[-1] - off),
                                        "converged_s": convergence_time(t, e_deg, off)}
            curves[scene["name"]][off] = (t, e_deg)
        results[scene["name"]] = res
        print(f"  {scene['name']}: baseline {base:+.2f} deg, {n_used} usable scans")

    errs = np.array([[r["offsets"][str(o)]["final_error_deg"] for o in OFFSETS_DEG] for r in results.values()])
    conv = np.array([[r["offsets"][str(o)]["converged_s"] for o in OFFSETS_DEG] for r in results.values()])
    worst = float(np.nanmax(np.abs(errs))) if errs.size else float("nan")
    all_conv = bool(np.all(np.isfinite(conv)) and np.nanmax(conv) <= 30.0) if conv.size else False
    summary = {"version": args.version, "offsets_deg": OFFSETS_DEG, "tolerance_deg": TOL_DEG,
               "scenes": results, "skipped": skipped, "worst_final_error_deg": worst,
               "all_converged_within_30s": all_conv, "kpi_pass": bool(worst <= TOL_DEG and all_conv)}
    Path(f"{outdir}/misalignment_{args.version}.json").write_text(json.dumps(summary, indent=2))

    print(f"\nSkipped (not enough driving above 3 m/s with low yaw rate): {', '.join(skipped) or 'none'}")
    print(f"\nFinal error [deg] after the whole scene, relative to the 0-deg baseline:")
    print(f"  {'scene':<12}{'base':>7}" + "".join(f"{o:>+7.1f}" for o in OFFSETS_DEG))
    for (n, r), row in zip(results.items(), errs):
        print(f"  {n:<12}{r['baseline_deg']:>+7.2f}" + "".join(f"{v:>+7.2f}" for v in row))
    print(f"\nTime to converge within {TOL_DEG} deg [s] (nan = not converged):")
    for (n, r), row in zip(results.items(), conv):
        print(f"  {n:<12}{'':>7}" + "".join(f"{v:>7.1f}" for v in row))
    print(f"\nWorst final error: {worst:.2f} deg; all converged within 30 s: {all_conv}  ->  "
          f"REQ_SYS_007: {'PASS' if summary['kpi_pass'] else 'FAIL'}")

    if curves:
        show = max(results, key=lambda n: results[n]["usable_scans"])
        fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
        for off, (t, e) in curves[show].items():
            line, = axes[0].plot(t, e, lw=1.2, label=f"{off:+.1f} deg")
            axes[0].axhspan(off - TOL_DEG, off + TOL_DEG, color=line.get_color(), alpha=0.08)
        axes[0].set(title=f"{show}: misalignment estimate over time (injected offsets)", xlabel="time [s]",
                    ylabel="estimate [deg]", ylim=(-4, 4))
        axes[0].legend(fontsize=7, ncol=3)
        axes[1].boxplot(errs, tick_labels=[f"{o:+.1f}" for o in OFFSETS_DEG])
        axes[1].axhspan(-TOL_DEG, TOL_DEG, color="green", alpha=0.15, label=f"±{TOL_DEG} deg (REQ_SYS_007)")
        axes[1].set(title="final error per injected offset (all scenes)", xlabel="injected offset [deg]",
                    ylabel="error [deg]")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(f"{outdir}/misalignment_{args.version}.png", dpi=110)
        print(f"Saved {outdir}/misalignment_{args.version}.json and .png  (plotted: {show})")


if __name__ == "__main__":
    main()
