"""Write golden input/output files for the C++ port of the speed/yaw EKF (ADR-0007).

Each sequence holds a time-sorted list of measurement events (wheel speed, IMU yaw rate, bicycle
curvature) and the Python reference filter's state and standard deviations after every processed event
(perception/rcf/ego/ekf.py, run_ekf). The C++ unit test feeds the same events and must match within 1e-4.

Two files (dataset licence: nuScenes-derived data is never committed):
    test/golden/ekf_synthetic.txt   committed; simulated drive with NaNs, an outlier and early IMU events
    test/golden/ekf_nuscenes.txt    git-ignored; CAN data of nuScenes-mini scenes (full + IMU-loss configs)

Format:
    rcf_golden ekf 1
    noise <accel_jerk> <yaw_acc> <bias_walk> <wheel> <imu> <bicycle> <gate>
    sequence <name> <use_wheel> <use_imu> <use_bicycle> <n_events> <n_outputs>
    <t> <kind 0=wheel 1=imu 2=bicycle> <value or nan>        (n_events lines)
    <t> <v> <yaw_rate> <accel> <bias> <std_v> <std_r> <std_a> <std_b>   (n_outputs lines)

Example (inside the dev container):
    python tools/golden/make_ekf_golden.py               # nuScenes-mini (local only)
    python tools/golden/make_ekf_golden.py --synthetic   # committed CI file
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "perception"))

from rcf.ego.ekf import EkfNoise, run_ekf  # noqa: E402

KIND = {"wheel": 0, "imu": 1, "bicycle": 2}
CONFIGS = {"full": ("wheel", "imu", "bicycle"), "no_imu": ("wheel", "bicycle")}
# calibration constants from the Week 3 studies (only consistency matters for equivalence)
RADIUS_M, RATIO, OFFSET_RAD, WHEELBASE_M = 0.302, 15.01, np.radians(0.9), 2.588


def fmt(v: float) -> str:
    return "nan" if not np.isfinite(v) else f"{v:.12g}"   # 12 digits: far below the 1e-4 tolerance


def write_sequence(lines, name, events, use):
    t, x, sd = run_ekf(events, use=use)
    lines.append(f"sequence {name} {int('wheel' in use)} {int('imu' in use)} {int('bicycle' in use)} "
                 f"{len(events)} {len(t)}")
    lines += [f"{fmt(et)} {KIND[k]} {fmt(v)}" for et, k, v in events]
    lines += [" ".join(fmt(v) for v in (ti, *xi, *si)) for ti, xi, si in zip(t, x, sd)]
    return len(t)


def synthetic_events(seed: int, duration: float = 10.0):
    rng = np.random.default_rng(seed)
    events = []
    for t in np.arange(0, 0.2, 0.01):                       # IMU before the first wheel message: ignored
        events.append((float(t), "imu", float(rng.normal(0, 0.01))))
    v = lambda t: 8 + 2 * np.sin(0.3 * t)                    # noqa: E731
    r = lambda t: 0.2 * np.sin(0.5 * t)                      # noqa: E731
    for t in np.arange(0.2, duration, 0.02):            # 50 Hz wheel + IMU, 25 Hz steering
        events.append((float(t + rng.uniform(0, 0.002)), "wheel", float(v(t) + rng.normal(0, 0.03))))
        events.append((float(t + 0.004), "imu", float(r(t) + 0.005 + rng.normal(0, 0.005))))
    for t in np.arange(0.2, duration, 0.04):
        events.append((float(t + 0.007), "bicycle", float(r(t) / v(t) + rng.normal(0, 0.001))))
    events.sort(key=lambda e: e[0])
    for i in rng.choice(len(events), 3, replace=False):     # missing values: skipped
        events[i] = (events[i][0], events[i][1], float("nan"))
    k = next(i for i, e in enumerate(events) if e[1] == "wheel" and e[0] > 5)
    events[k] = (events[k][0], "wheel", events[k][2] + 5.0)  # wheel-speed spike: must be gated out
    return events


def nuscenes_events(dataroot, scene_name):
    from nuscenes.can_bus.can_bus_api import NuScenesCanBus

    from rcf.ego.can_signals import load_scene_can, rpm_to_mps
    sc = load_scene_can(NuScenesCanBus(dataroot=dataroot), scene_name)
    events = [(float(t), "wheel", float(v)) for t, v in
              zip(sc.wheel_t, rpm_to_mps(sc.wheel_rpm[:, 2:4].mean(axis=1), RADIUS_M))]
    events += [(float(t), "imu", float(r)) for t, r in zip(sc.imu_t, sc.imu_yaw_rate)]
    kappa = np.tan((sc.steer_rad - OFFSET_RAD) / RATIO) / WHEELBASE_M
    events += [(float(t), "bicycle", float(k)) for t, k in zip(sc.steer_t, kappa)]
    events.sort(key=lambda e: e[0])
    return events


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataroot", default="/datasets/nuscenes")
    ap.add_argument("--scenes", nargs="+", default=["scene-0061", "scene-0103"])
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--outdir", default="ros2_ws/src/rcf_ego_motion/test/golden")
    args = ap.parse_args()
    n = EkfNoise()
    lines = ["rcf_golden ekf 1",
             f"noise {n.accel_jerk} {n.yaw_acc} {n.bias_walk} {n.wheel} {n.imu} {n.bicycle} 5.0"]
    total = 0
    if args.synthetic:
        ev = synthetic_events(0)
        for cfg, use in CONFIGS.items():
            total += write_sequence(lines, f"synthetic_0_{cfg}", ev, use)
        total += write_sequence(lines, "synthetic_0_wheel_only", ev, ("wheel",))
        total += write_sequence(lines, "synthetic_1_full", synthetic_events(1), CONFIGS["full"])
    else:
        for name in args.scenes:
            ev = nuscenes_events(args.dataroot, name)
            for cfg, use in CONFIGS.items():
                total += write_sequence(lines, f"{name}_{cfg}", ev, use)
            print(f"  {name}: {len(ev)} events")
    out = Path(args.outdir) / ("ekf_synthetic.txt" if args.synthetic else "ekf_nuscenes.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out}: {sum(l.startswith('sequence') for l in lines)} sequences, {total} filter outputs, "
          f"{out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
