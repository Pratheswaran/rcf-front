"""Week 3, step 2: bicycle-model EKF for speed and yaw rate, with sensor-loss ablations.

Needs the wheel calibration from step 1 (outputs/ego/can_speed_<version>.json).
Calibrates on training scenes (IMU sign/gain, steering ratio + offset), evaluates on validation scenes.

Example (inside the dev container):
    python tools/ego/ekf_study.py --version v1.0-mini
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
from nuscenes.utils.splits import create_splits_scenes  # noqa: E402

from rcf.ego.can_signals import interp, load_scene_can, rpm_to_mps  # noqa: E402
from rcf.ego.ekf import run_ekf  # noqa: E402
from rcf.ego.vehicle_model import ZOE_WHEELBASE_M, bicycle_yaw_rate, calibrate_steering  # noqa: E402

SPLITS = {"v1.0-mini": ("mini_train", "mini_val"), "v1.0-trainval": ("train", "val")}
CONFIGS = {  # name -> sensors used by the EKF
    "EKF full": ("wheel", "imu", "bicycle"),
    "EKF no IMU": ("wheel", "bicycle"),
    "EKF no steering": ("wheel", "imu"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataroot", default="/datasets/nuscenes")
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--outdir", default="outputs/ego")
    args = ap.parse_args()
    outdir = Path(args.outdir)
    calib_file = outdir / f"can_speed_{args.version}.json"
    if not calib_file.exists():
        raise SystemExit(f"Run tools/ego/can_speed_study.py first (missing {calib_file})")
    calib = json.loads(calib_file.read_text())
    radius, delay = calib["calibrated_radius_m"], calib["wheel_msg_delay_s"]

    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    can = NuScenesCanBus(dataroot=args.dataroot)
    splits = create_splits_scenes()
    tr_name, va_name = SPLITS[args.version]
    scenes = {s["name"]: load_scene_can(can, s["name"]) for s in nusc.scene
              if int(s["name"][-4:]) not in can.can_blacklist}
    train = [n for n in scenes if n in splits[tr_name]]
    val = [n for n in scenes if n in splits[va_name]]

    def wheel_v(sc, t):
        return interp(t, sc.wheel_t - delay, rpm_to_mps(sc.wheel_rpm[:, 2:4].mean(axis=1), radius))

    # --- calibration on training scenes: IMU gain/sign and steering ratio/offset
    imu_x, ref_y, v_c, s_c, r_c = [], [], [], [], []
    for n in train:
        sc = scenes[n]
        imu_x.append(interp(sc.pose_t, sc.imu_t, sc.imu_yaw_rate))
        ref_y.append(sc.pose_yaw_rate)
        v_c.append(wheel_v(sc, sc.pose_t))
        s_c.append(interp(sc.pose_t, sc.steer_t, sc.steer_rad))
        r_c.append(sc.pose_yaw_rate)
    ix, ry = np.concatenate(imu_x), np.concatenate(ref_y)
    ok = np.isfinite(ix) & np.isfinite(ry)
    imu_gain = float(np.dot(ix[ok], ry[ok]) / np.dot(ix[ok], ix[ok]))
    imu_sign = 1.0 if imu_gain >= 0 else -1.0
    ratio, offset = calibrate_steering(np.concatenate(v_c), np.concatenate(s_c), np.concatenate(r_c))

    # --- run every scene
    rows, traces = {}, {}
    pooled = {k: [] for k in ("v_ref", "r_ref", "v_wheel", "r_imu", "r_bike", *[f"v {c}" for c in CONFIGS],
                              *[f"r {c}" for c in CONFIGS], "split")}
    for n, sc in scenes.items():
        events = [(t, "wheel", v) for t, v in zip(sc.wheel_t - delay,
                                                  rpm_to_mps(sc.wheel_rpm[:, 2:4].mean(axis=1), radius))]
        events += [(t, "imu", imu_sign * r) for t, r in zip(sc.imu_t, sc.imu_yaw_rate)]
        kappa = np.tan((sc.steer_rad - offset) / ratio) / ZOE_WHEELBASE_M
        events += [(t, "bicycle", k) for t, k in zip(sc.steer_t, kappa)]
        events.sort(key=lambda e: e[0])

        v_ref, r_ref = sc.pose_vel[:, 0], sc.pose_yaw_rate
        v_wheel = wheel_v(sc, sc.pose_t)
        r_imu = imu_sign * interp(sc.pose_t, sc.imu_t, sc.imu_yaw_rate)
        r_bike = bicycle_yaw_rate(v_wheel, interp(sc.pose_t, sc.steer_t, sc.steer_rad), ratio, offset)
        res = {}
        for cfg, use in CONFIGS.items():
            t, x, sd = run_ekf(events, use=use)
            res[cfg] = (interp(sc.pose_t, t, x[:, 0]), interp(sc.pose_t, t, x[:, 1]), interp(sc.pose_t, t, x[:, 3]))
        traces[n] = dict(t=sc.pose_t, v_ref=v_ref, r_ref=r_ref, v_wheel=v_wheel, r_imu=r_imu, r_bike=r_bike, res=res)
        pooled["v_ref"].append(v_ref)
        pooled["r_ref"].append(r_ref)
        pooled["v_wheel"].append(v_wheel)
        pooled["r_imu"].append(r_imu)
        pooled["r_bike"].append(r_bike)
        for cfg in CONFIGS:
            pooled[f"v {cfg}"].append(res[cfg][0])
            pooled[f"r {cfg}"].append(res[cfg][1])
        pooled["split"].append(np.full(len(v_ref), "train" if n in train else "val"))
        rows[n] = {"split": "train" if n in train else "val",
                   "max_abs_yaw_rate": float(np.nanmax(np.abs(r_ref))),
                   "final_gyro_bias": float(res["EKF full"][2][np.isfinite(res["EKF full"][2])][-1])}

    P = {k: np.concatenate(v) for k, v in pooled.items()}

    def rmse(est, which):
        mask = (P["split"] == which) & (P["v_ref"] > 1.0) & np.isfinite(est) & np.isfinite(P["v_ref"])
        ref = P["v_ref"] if est is P["v_wheel"] or any(est is P[f"v {c}"] for c in CONFIGS) else P["r_ref"]
        return float(np.sqrt(np.mean((est[mask] - ref[mask]) ** 2))) if mask.any() else float("nan")

    speed = {"wheels only": P["v_wheel"], **{c: P[f"v {c}"] for c in CONFIGS}}
    yaw = {"IMU only": P["r_imu"], "bicycle only": P["r_bike"], **{c: P[f"r {c}"] for c in CONFIGS}}
    table = {"speed_rmse_mps": {k: {s: rmse(v, s) for s in ("train", "val")} for k, v in speed.items()},
             "yaw_rate_rmse_deg_s": {k: {s: np.degrees(rmse(v, s)) for s in ("train", "val")} for k, v in yaw.items()}}

    summary = {"version": args.version, "wheel_radius_m": radius, "wheel_delay_s": delay,
               "imu_gain_vs_reference": imu_gain, "steering_ratio": ratio, "steering_offset_deg": np.degrees(offset),
               "wheelbase_m": ZOE_WHEELBASE_M, **table, "per_scene": rows}
    Path(f"{outdir}/ekf_{args.version}.json").write_text(json.dumps(summary, indent=2))

    print(f"\nCalibration (train scenes): IMU gain vs reference {imu_gain:+.3f}, "
          f"steering ratio {ratio:.2f}, steering offset {np.degrees(offset):+.2f} deg")
    print("\nSpeed RMSE [m/s] (moving)         train     val")
    for k, v in table["speed_rmse_mps"].items():
        print(f"  {k:<30}{v['train']:>8.3f}{v['val']:>8.3f}")
    print("\nYaw-rate RMSE [deg/s] (moving)    train     val")
    for k, v in table["yaw_rate_rmse_deg_s"].items():
        print(f"  {k:<30}{v['train']:>8.2f}{v['val']:>8.2f}")
    print("\nPer scene: max |yaw rate| [deg/s], learned gyro bias [deg/s]")
    for n, r in rows.items():
        print(f"  {n:<12}{r['split']:<6}{np.degrees(r['max_abs_yaw_rate']):>8.1f}{np.degrees(r['final_gyro_bias']):>9.3f}")

    show = max(val or list(scenes), key=lambda n: rows[n]["max_abs_yaw_rate"])
    tr = traces[show]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4))
    axes[0].plot(tr["t"], np.degrees(tr["r_ref"]), "k", lw=2, label="reference")
    axes[0].plot(tr["t"], np.degrees(tr["r_bike"]), "tab:orange", lw=1, label="bicycle model (steering)")
    axes[0].plot(tr["t"], np.degrees(tr["res"]["EKF no IMU"][1]), "tab:green", lw=1, label="EKF no IMU")
    axes[0].plot(tr["t"], np.degrees(tr["res"]["EKF full"][1]), "tab:blue", lw=1, label="EKF full")
    axes[0].set(title=f"{show}: yaw rate", xlabel="time [s]", ylabel="deg/s")
    axes[0].legend(fontsize=8)
    axes[1].plot(tr["t"], tr["v_wheel"] - tr["v_ref"], "tab:orange", lw=1, label="wheels only")
    axes[1].plot(tr["t"], tr["res"]["EKF full"][0] - tr["v_ref"], "tab:blue", lw=1, label="EKF full")
    axes[1].axhspan(-0.1, 0.1, color="green", alpha=0.15, label="REQ_SYS_004 band")
    axes[1].set(title="speed error vs reference", xlabel="time [s]", ylabel="m/s")
    axes[1].legend(fontsize=8)
    axes[2].plot(tr["t"], np.degrees(tr["res"]["EKF full"][2]), "tab:purple")
    axes[2].set(title="learned IMU yaw-rate bias (EKF full)", xlabel="time [s]", ylabel="deg/s")
    fig.tight_layout()
    fig.savefig(f"{outdir}/ekf_{args.version}.png", dpi=110)
    print(f"\nSaved {outdir}/ekf_{args.version}.json and .png  (plotted: {show})")


if __name__ == "__main__":
    main()
