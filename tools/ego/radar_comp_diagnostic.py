"""Week 3, step 3b: why does our Doppler compensation disagree with the dataset's? Who lags whom?

1. Reverse-engineer the sensor velocity the dataset used: for each scan,
   vr_dataset_comp - vr_raw = u . v_used   ->   least squares gives v_used (2D, radar frame).
   Compare v_used with our radar estimate, the reference speed, and the lever-arm term (yaw rate x mount x).
2. Stationary-target residual: after compensation, stationary returns should show ~0 radial velocity.
   Lower residual = better compensation (label-free, so it can judge both methods fairly).
3. Time lag of the localisation reference relative to radar and wheels.

Example (inside the dev container):
    python tools/ego/radar_comp_diagnostic.py --version v1.0-mini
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

from radar_ego_study import VX, VXC, VY, VYC, X, Y, radar_chain  # noqa: E402  (same folder)
from rcf.ego.can_signals import interp, load_scene_can, rpm_to_mps  # noqa: E402
from rcf.ego.radar_ego import compensate_radial, radial_geometry, ransac_sensor_velocity  # noqa: E402

LAGS = np.arange(-0.25, 0.2501, 0.01)


def lag_curve(t_a, v_a, t_b, v_b):
    """Sum of squared differences between v_a(t) and v_b(t + d) for each lag d (d > 0: b is late)."""
    out = np.zeros(len(LAGS))
    cnt = np.zeros(len(LAGS))
    for i, d in enumerate(LAGS):
        vb = interp(t_a + d, t_b, v_b)
        ok = np.isfinite(vb) & np.isfinite(v_a) & (v_a > 1.0)
        out[i] = np.sum((v_a[ok] - vb[ok]) ** 2)
        cnt[i] = ok.sum()
    return out, cnt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataroot", default="/datasets/nuscenes")
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--outdir", default="outputs/ego")
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    calib = json.loads((outdir / f"can_speed_{args.version}.json").read_text())

    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    can = NuScenesCanBus(dataroot=args.dataroot)
    rows = {k: [] for k in ("speed", "yaw", "mount_x", "v_used_x", "v_used_y", "v_ours_x", "v_ours_y",
                            "diff_rms", "res_ours", "res_dataset", "scene")}
    lag_ref_vs_radar = np.zeros(len(LAGS))
    lag_ref_vs_wheel = np.zeros(len(LAGS))
    lag_wheel_vs_radar = np.zeros(len(LAGS))
    rng = np.random.default_rng(0)

    for scene in nusc.scene:
        if int(scene["name"][-4:]) in can.can_blacklist:
            continue
        sc = load_scene_can(can, scene["name"])
        wheel_v = rpm_to_mps(sc.wheel_rpm[:, 2:4].mean(axis=1), calib["calibrated_radius_m"])
        t_r, v_r = [], []
        for sd in radar_chain(nusc, scene):
            cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
            R2 = Quaternion(cs["rotation"]).rotation_matrix[:2, :2]
            p = RadarPointCloud.from_file(str(Path(nusc.dataroot) / sd["filename"])).points.T
            t = (sd["timestamp"] - sc.t0_us) * 1e-6
            u, vr = radial_geometry(p[:, X], p[:, Y], p[:, VX], p[:, VY])
            _, vr_ds = radial_geometry(p[:, X], p[:, Y], p[:, VXC], p[:, VYC])
            v_s, inl = ransac_sensor_velocity(u, vr, rng=rng)
            if v_s is None or len(vr) < 5:
                continue
            v_used, *_ = np.linalg.lstsq(u, vr_ds - vr, rcond=None)  # what the dataset compensated with
            ours = compensate_radial(u, vr, v_s)
            rows["speed"].append(float(interp(np.array([t]), sc.pose_t, sc.pose_vel[:, 0])[0]))
            rows["yaw"].append(float(interp(np.array([t]), sc.pose_t, sc.pose_yaw_rate)[0]))
            rows["mount_x"].append(cs["translation"][0])
            vu, vo = R2 @ v_used, R2 @ v_s
            rows["v_used_x"].append(vu[0])
            rows["v_used_y"].append(vu[1])
            rows["v_ours_x"].append(vo[0])
            rows["v_ours_y"].append(vo[1])
            rows["diff_rms"].append(float(np.sqrt(np.mean((ours - vr_ds) ** 2))))
            rows["res_ours"].append(float(np.sqrt(np.mean(ours[inl] ** 2))))
            rows["res_dataset"].append(float(np.sqrt(np.mean(vr_ds[inl] ** 2))))
            rows["scene"].append(scene["name"])
            t_r.append(t)
            v_r.append(vo[0])
        t_r, v_r = np.array(t_r), np.array(v_r)
        a, _ = lag_curve(t_r, v_r, sc.pose_t, sc.pose_vel[:, 0])
        lag_ref_vs_radar += a
        b, _ = lag_curve(sc.wheel_t, wheel_v, sc.pose_t, sc.pose_vel[:, 0])
        lag_ref_vs_wheel += b
        c, _ = lag_curve(t_r, v_r, sc.wheel_t, wheel_v)
        lag_wheel_vs_radar += c

    R = {k: np.array(v) for k, v in rows.items()}
    moving = R["speed"] > 1.0
    lever = R["yaw"] * R["mount_x"]

    def slope(x, y, m):
        return float(np.dot(x[m], y[m]) / np.dot(x[m], x[m]))

    turning = moving & (np.abs(np.degrees(R["yaw"])) > 5)
    result = {
        "dataset_used_lateral_vs_lever_arm_slope": slope(lever, R["v_used_y"], turning),
        "ours_lateral_vs_lever_arm_slope": slope(lever, R["v_ours_y"], turning),
        "dataset_used_speed_vs_reference_ratio": slope(R["speed"], R["v_used_x"], moving),
        "ours_speed_vs_reference_ratio": slope(R["speed"], R["v_ours_x"], moving),
        "stationary_residual_rms_ours": float(np.sqrt(np.mean(R["res_ours"][moving] ** 2))),
        "stationary_residual_rms_dataset": float(np.sqrt(np.mean(R["res_dataset"][moving] ** 2))),
        "lag_ref_behind_radar_s": float(LAGS[np.argmin(lag_ref_vs_radar)]),
        "lag_ref_behind_wheels_s": float(LAGS[np.argmin(lag_ref_vs_wheel)]),
        "lag_wheels_behind_radar_s": float(LAGS[np.argmin(lag_wheel_vs_radar)]),
    }
    bins = [(0, 3), (3, 6), (6, 9), (9, 15)]
    result["diff_rms_by_speed"] = {f"{a}-{b} m/s": float(np.sqrt(np.mean(R["diff_rms"][(R["speed"] >= a) & (R["speed"] < b)] ** 2)))
                                   if ((R["speed"] >= a) & (R["speed"] < b)).any() else None for a, b in bins}
    ybins = [(0, 3), (3, 10), (10, 20), (20, 90)]
    ay = np.abs(np.degrees(R["yaw"]))
    result["diff_rms_by_yaw"] = {f"{a}-{b} deg/s": float(np.sqrt(np.mean(R["diff_rms"][moving & (ay >= a) & (ay < b)] ** 2)))
                                 if (moving & (ay >= a) & (ay < b)).any() else None for a, b in ybins}
    Path(f"{outdir}/radar_comp_diag_{args.version}.json").write_text(json.dumps(result, indent=2))

    print("\n1) Velocity the DATASET used for compensation (reverse-engineered), vs ours:")
    print(f"   lateral part vs lever-arm term (1.0 = includes lever arm, 0 = ignores it): "
          f"dataset {result['dataset_used_lateral_vs_lever_arm_slope']:.2f}   ours {result['ours_lateral_vs_lever_arm_slope']:.2f}")
    print(f"   forward part vs reference speed (1.0 = same scale): "
          f"dataset {result['dataset_used_speed_vs_reference_ratio']:.3f}   ours {result['ours_speed_vs_reference_ratio']:.3f}")
    print("   disagreement (ours - dataset) by speed: " + ", ".join(
        f"{k} {v:.3f}" for k, v in result["diff_rms_by_speed"].items() if v is not None))
    print("   disagreement by turning rate:          " + ", ".join(
        f"{k} {v:.3f}" for k, v in result["diff_rms_by_yaw"].items() if v is not None))
    print("\n2) Stationary-target residual after compensation (lower = better):")
    print(f"   ours {result['stationary_residual_rms_ours']:.3f} m/s   dataset {result['stationary_residual_rms_dataset']:.3f} m/s")
    print("\n3) Time lags (positive = second signal is late):")
    print(f"   reference vs radar:  {result['lag_ref_behind_radar_s'] * 1000:+.0f} ms")
    print(f"   reference vs wheels: {result['lag_ref_behind_wheels_s'] * 1000:+.0f} ms")
    print(f"   wheels vs radar:     {result['lag_wheels_behind_radar_s'] * 1000:+.0f} ms")

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.2))
    axes[0].scatter(lever[turning], R["v_used_y"][turning], s=4, alpha=0.4, label="dataset used")
    axes[0].scatter(lever[turning], R["v_ours_y"][turning], s=4, alpha=0.4, label="ours (radar fit)")
    lim = np.nanmax(np.abs(lever[turning])) if turning.any() else 1
    axes[0].plot([-lim, lim], [-lim, lim], "k--", lw=1, label="slope 1 (lever arm included)")
    axes[0].set(title="lateral sensor velocity vs yaw rate x mount", xlabel="lever-arm term [m/s]",
                ylabel="lateral velocity used [m/s]")
    axes[0].legend(fontsize=8)
    axes[1].scatter(R["speed"][moving], R["v_used_x"][moving] - R["speed"][moving], s=4, alpha=0.4, label="dataset used")
    axes[1].scatter(R["speed"][moving], R["v_ours_x"][moving] - R["speed"][moving], s=4, alpha=0.4, label="ours")
    axes[1].axhline(0, color="k", lw=1)
    axes[1].set(title="forward velocity minus reference", xlabel="reference speed [m/s]", ylabel="m/s")
    axes[1].legend(fontsize=8)
    for curve, lab in ((lag_ref_vs_radar, "reference vs radar"), (lag_ref_vs_wheel, "reference vs wheels"),
                       (lag_wheel_vs_radar, "wheels vs radar")):
        axes[2].plot(LAGS * 1000, curve / curve.min(), label=lab)
    axes[2].set(title="lag search (normalised error)", xlabel="lag of second signal [ms]", ylabel="error / min")
    axes[2].set_ylim(0.9, 3)
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{outdir}/radar_comp_diag_{args.version}.png", dpi=110)
    print(f"\nSaved {outdir}/radar_comp_diag_{args.version}.json and .png")


if __name__ == "__main__":
    main()
