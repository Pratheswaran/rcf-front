"""Week 3, step 1: how well do the wheel-speed sensors measure the car's speed?

1. Calibrate the effective wheel radius on the training scenes (the radius is not documented).
2. Estimate the wheel-speed message delay (timestamps are receive times).
3. Evaluate speed error on the held-out validation scenes against the localisation reference.
KPI: REQ_SYS_004 asks for ego-speed RMSE <= 0.1 m/s.

Example (inside the dev container):
    python tools/ego/can_speed_study.py --version v1.0-mini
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

from rcf.ego.can_signals import (  # noqa: E402
    TYRE_SPEC_RADIUS_M, calibrate_wheel_radius, interp, load_scene_can, rpm_to_mps,
)

SPLITS = {"v1.0-mini": ("mini_train", "mini_val"), "v1.0-trainval": ("train", "val")}
REAR = [2, 3]  # Renault Zoe is front-wheel drive: rear wheels roll freely (no traction slip)


def rear_rpm(sc):
    return sc.wheel_rpm[:, REAR].mean(axis=1)


def rmse(a, b, mask=None):
    ok = np.isfinite(a) & np.isfinite(b) & (mask if mask is not None else True)
    return float(np.sqrt(np.mean((a[ok] - b[ok]) ** 2))) if ok.any() else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataroot", default="/datasets/nuscenes")
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--outdir", default="outputs/ego")
    args = ap.parse_args()

    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    can = NuScenesCanBus(dataroot=args.dataroot)
    train_name, val_name = SPLITS[args.version]
    splits = create_splits_scenes()
    names = [s["name"] for s in nusc.scene]
    scenes = {n: load_scene_can(can, n) for n in names if int(n[-4:]) not in can.can_blacklist}
    train = [n for n in scenes if n in splits[train_name]]
    val = [n for n in scenes if n in splits[val_name]]

    # 1+2) wheel-message delay and effective radius, fitted jointly on the training scenes:
    #      for each candidate delay, fit the best radius, keep the delay with the lowest error
    offsets = np.arange(-0.15, 0.1501, 0.005)
    errs = np.zeros(len(offsets))
    radii = np.zeros(len(offsets))
    v_train = np.concatenate([scenes[n].pose_vel[:, 0] for n in train])
    for i, d in enumerate(offsets):
        rpm = np.concatenate([interp(scenes[n].pose_t, scenes[n].wheel_t - d, rear_rpm(scenes[n])) for n in train])
        radii[i] = calibrate_wheel_radius(rpm, v_train)
        errs[i] = rmse(rpm_to_mps(rpm, radii[i]), v_train, v_train > 1.0)
    best = int(np.argmin(errs))
    delay_s, radius = float(offsets[best]), float(radii[best])

    # 3) evaluate every scene with spec radius vs calibrated radius (+ delay)
    per_scene = {}
    for n in scenes:
        sc = scenes[n]
        v_ref = sc.pose_vel[:, 0]
        moving = v_ref > 1.0
        v_spec = interp(sc.pose_t, sc.wheel_t, rpm_to_mps(rear_rpm(sc), TYRE_SPEC_RADIUS_M))
        v_cal = interp(sc.pose_t, sc.wheel_t - delay_s, rpm_to_mps(rear_rpm(sc), radius))
        per_scene[n] = {"split": "train" if n in train else "val",
                        "mean_speed_mps": float(np.nanmean(v_ref)), "max_speed_mps": float(np.nanmax(v_ref)),
                        "rmse_spec_radius": rmse(v_spec, v_ref, moving),
                        "rmse_calibrated": rmse(v_cal, v_ref, moving)}

    val_rmse = float(np.sqrt(np.mean([per_scene[n]["rmse_calibrated"] ** 2 for n in val])))
    summary = {"version": args.version, "train_scenes": train, "val_scenes": val,
               "tyre_spec_radius_m": TYRE_SPEC_RADIUS_M, "calibrated_radius_m": radius,
               "wheel_msg_delay_s": delay_s, "val_rmse_mps": val_rmse,
               "kpi_req_sys_004_mps": 0.1, "kpi_pass": val_rmse <= 0.1, "per_scene": per_scene}
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    Path(f"{outdir}/can_speed_{args.version}.json").write_text(json.dumps(summary, indent=2))

    print(f"\nTrain scenes: {len(train)}, validation scenes: {len(val)}")
    print(f"Tyre-spec radius: {TYRE_SPEC_RADIUS_M:.3f} m  ->  calibrated effective radius: {radius:.4f} m "
          f"({(radius / TYRE_SPEC_RADIUS_M - 1) * 100:+.1f}%)")
    print(f"Wheel-speed message delay: {delay_s * 1000:+.0f} ms (positive = arrives late)")
    print(f"\n  {'scene':<12}{'split':<7}{'mean v':>8}{'max v':>8}{'RMSE spec':>11}{'RMSE calib':>12}   (m/s, moving only)")
    for n, r in per_scene.items():
        print(f"  {n:<12}{r['split']:<7}{r['mean_speed_mps']:>8.2f}{r['max_speed_mps']:>8.2f}"
              f"{r['rmse_spec_radius']:>11.3f}{r['rmse_calibrated']:>12.3f}")
    print(f"\nValidation RMSE (calibrated): {val_rmse:.3f} m/s  ->  REQ_SYS_004 (<= 0.1 m/s): "
          f"{'PASS' if val_rmse <= 0.1 else 'FAIL'}")

    # figure: scene-0061 speed traces + residuals, and delay curve
    show = "scene-0061" if "scene-0061" in scenes else next(iter(scenes))
    sc = scenes[show]
    v_ref = sc.pose_vel[:, 0]
    v_spec = interp(sc.pose_t, sc.wheel_t, rpm_to_mps(rear_rpm(sc), TYRE_SPEC_RADIUS_M))
    v_cal = interp(sc.pose_t, sc.wheel_t - delay_s, rpm_to_mps(rear_rpm(sc), radius))
    fig, axes = plt.subplots(1, 3, figsize=(17, 4))
    axes[0].plot(sc.pose_t, v_ref, "k", lw=2, label="reference (localisation)")
    axes[0].plot(sc.pose_t, v_spec, "tab:orange", lw=1, label=f"wheels, spec r={TYRE_SPEC_RADIUS_M:.3f} m")
    axes[0].plot(sc.pose_t, v_cal, "tab:blue", lw=1, label=f"wheels, calibrated r={radius:.3f} m")
    axes[0].set(title=f"{show}: speed", xlabel="time [s]", ylabel="m/s")
    axes[0].legend(fontsize=8)
    axes[1].plot(sc.pose_t, v_spec - v_ref, "tab:orange", lw=1, label="spec radius")
    axes[1].plot(sc.pose_t, v_cal - v_ref, "tab:blue", lw=1, label="calibrated + delay")
    axes[1].axhspan(-0.1, 0.1, color="green", alpha=0.15, label="REQ_SYS_004 band (±0.1 m/s)")
    axes[1].set(title="speed error (wheels - reference)", xlabel="time [s]", ylabel="m/s")
    axes[1].legend(fontsize=8)
    axes[2].plot(offsets * 1000, errs, "k")
    axes[2].axvline(delay_s * 1000, color="tab:red", ls="--", label=f"best: {delay_s * 1000:+.0f} ms")
    axes[2].set(title="wheel message delay search (train scenes)", xlabel="assumed delay [ms]",
                ylabel="RMSE [m/s]")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{outdir}/can_speed_{args.version}.png", dpi=110)
    print(f"Saved {outdir}/can_speed_{args.version}.json and .png")


if __name__ == "__main__":
    main()
