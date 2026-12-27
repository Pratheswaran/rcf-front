"""Write golden input/output files for the C++ port of radar Doppler ego-velocity (ADR-0007).

For every radar scan of the chosen nuScenes scenes it records the raw inputs (point positions and
velocity fields, mount pose, yaw rate, sign convention), the exact RANSAC index pairs the Python
reference sampled, and the Python outputs (sensor velocity, inlier mask, ego velocity after lever-arm
correction, compensated radial velocities). Synthetic edge cases are appended (too few points, all
targets moving). The C++ unit test replays the same pairs and must match within 1e-4.

Plain-text format (one value group per line, easy to parse without a JSON library):
    rcf_golden radar_ego 1
    params <threshold> <iterations> <min_inliers> <min_inlier_ratio>
    scan <name> <n_points> <n_pairs> <sign> <yaw_rate> <mount_x> <mount_y> <r00> <r01> <r10> <r11>
    <x> <y> <vx> <vy>                         (n_points lines)
    <i> <j>                                   (n_pairs lines)
    expect <valid 0/1> <v_s_x> <v_s_y> <v_ego_x> <v_ego_y> <n_inliers>
    mask <0/1 x n_points>
    comp <compensated radial velocity x n_points>

Two files (the dataset licence forbids committing nuScenes data, so CI runs on synthetic scans):
    test/golden/radar_ego_synthetic.txt   committed; simulated scans + edge cases  (--synthetic)
    test/golden/radar_ego_nuscenes.txt    git-ignored; real nuScenes-mini scans    (default)
The C++ test checks every file that is present.

Example (inside the dev container):
    python tools/golden/make_radar_ego_golden.py               # real scans (local only)
    python tools/golden/make_radar_ego_golden.py --synthetic   # committed CI file
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "perception"))

from nuscenes.nuscenes import NuScenes  # noqa: E402
from nuscenes.utils.data_classes import RadarPointCloud  # noqa: E402
from pyquaternion import Quaternion  # noqa: E402

from rcf.ego.radar_ego import compensate_radial, radial_geometry, ransac_sensor_velocity, sensor_to_ego_velocity  # noqa: E402

X, Y, VX, VY = 0, 1, 6, 7
PARAMS = dict(threshold=0.25, iterations=60, min_inliers=6, min_inlier_ratio=0.3)


def radar_chain(nusc, scene):
    sd = nusc.get("sample_data", nusc.get("sample", scene["first_sample_token"])["data"]["RADAR_FRONT"])
    while sd["prev"]:
        sd = nusc.get("sample_data", sd["prev"])
    while sd:
        yield sd
        sd = nusc.get("sample_data", sd["next"]) if sd["next"] else None


def yaw_rate_fn(dataroot, scene_name):
    try:
        from nuscenes.can_bus.can_bus_api import NuScenesCanBus

        from rcf.ego.can_signals import load_scene_can
        sc = load_scene_can(NuScenesCanBus(dataroot=dataroot), scene_name)
        # np.interp holds the edge value: the first radar scans can precede the first CAN message
        return lambda ts: float(np.interp((ts - sc.t0_us) * 1e-6, sc.pose_t, sc.pose_yaw_rate))
    except Exception as e:
        print(f"  note: no CAN for {scene_name} ({type(e).__name__}); yaw rate 0")
        return lambda ts: 0.0


def record(lines, name, x, y, vx, vy, sign, yaw, mount, R2, seed):
    values = np.concatenate([x, y, vx, vy, [sign, yaw], mount, R2.ravel()])
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name}: non-finite input (NaN/inf) would corrupt the golden file")
    u, vr = radial_geometry(x, y, vx, vy)
    vr = sign * vr
    log = []
    v_s, inl = ransac_sensor_velocity(u, vr, rng=np.random.default_rng(seed), sample_log=log, **PARAMS)
    lines.append(f"scan {name} {len(x)} {len(log)} {sign:.17g} {yaw:.17g} {mount[0]:.17g} {mount[1]:.17g} "
                 + " ".join(f"{v:.17g}" for v in R2.ravel()))
    lines += [f"{a:.17g} {b:.17g} {c:.17g} {d:.17g}" for a, b, c, d in zip(x, y, vx, vy)]
    lines += [f"{i} {j}" for i, j in log]
    if v_s is None:
        lines.append(f"expect 0 0 0 0 0 {int(inl.sum())}")
        lines.append("mask " + " ".join(str(int(b)) for b in inl))
        lines.append("comp")
        return False
    v_ego = sensor_to_ego_velocity(R2 @ v_s, mount, yaw)
    comp = compensate_radial(u, vr, v_s)
    lines.append(f"expect 1 {v_s[0]:.17g} {v_s[1]:.17g} {v_ego[0]:.17g} {v_ego[1]:.17g} {int(inl.sum())}")
    lines.append("mask " + " ".join(str(int(b)) for b in inl))
    lines.append("comp " + " ".join(f"{c:.17g}" for c in comp))
    return True


def nuscenes_scans(args, lines):
    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    n_valid = n_scans = 0
    for name in args.scenes:
        scene = next(s for s in nusc.scene if s["name"] == name)
        yaw_at = yaw_rate_fn(args.dataroot, name)
        chain = list(radar_chain(nusc, scene))
        # sign convention as in tools/ego/radar_ego_study.py: forward driving must give v_x > 0
        sign = 1.0
        for sd in chain[: args.max_scans]:
            cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
            R2 = Quaternion(cs["rotation"]).rotation_matrix[:2, :2]
            p = RadarPointCloud.from_file(str(Path(nusc.dataroot) / sd["filename"])).points.T
            u, vr = radial_geometry(p[:, X], p[:, Y], p[:, VX], p[:, VY])
            v_s, _ = ransac_sensor_velocity(u, vr, rng=np.random.default_rng(0), **PARAMS)
            if v_s is not None and abs((R2 @ v_s)[0]) > 2:
                sign = 1.0 if (R2 @ v_s)[0] > 0 else -1.0
                break
        for k, sd in enumerate(chain[: args.max_scans]):
            cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
            R2 = Quaternion(cs["rotation"]).rotation_matrix[:2, :2]
            mount = np.array(cs["translation"][:2])
            p = RadarPointCloud.from_file(str(Path(nusc.dataroot) / sd["filename"])).points.T
            n_valid += record(lines, f"{name}_{k:03d}", p[:, X], p[:, Y], p[:, VX], p[:, VY], sign,
                              yaw_at(sd["timestamp"]), mount, R2, seed=k)
            n_scans += 1
        print(f"  {name}: {min(len(chain), args.max_scans)} scans, Doppler sign {sign:+.0f}")
    return n_valid, n_scans


def synthetic_scans(lines, count=40):
    rng = np.random.default_rng(0)
    n_valid = 0
    for k in range(count):
        n = int(rng.integers(20, 90))
        x, y = rng.uniform(2, 50, n), rng.uniform(-20, 20, n)
        r = np.hypot(x, y)
        u = np.c_[x / r, y / r]
        v_s = np.array([rng.uniform(0, 15), rng.normal(0, 0.5)])
        vr = -(u @ v_s) + rng.normal(0, 0.05, n)
        moving = rng.random(n) < 0.3
        vr[moving] += rng.uniform(-10, 10, moving.sum())
        th = rng.uniform(-0.05, 0.05)
        R2 = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        n_valid += record(lines, f"synthetic_{k:03d}", x, y, vr * u[:, 0], vr * u[:, 1], -1.0 if k % 2 else 1.0,
                          float(rng.normal(0, 0.2)), np.array([3.4, rng.normal(0, 0.3)]), R2, seed=k)
    return n_valid, count


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataroot", default="/datasets/nuscenes")
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--scenes", nargs="+", default=["scene-0061", "scene-0103"])
    ap.add_argument("--max-scans", type=int, default=60)
    ap.add_argument("--synthetic", action="store_true", help="simulated scans only (committed CI golden file)")
    ap.add_argument("--outdir", default="ros2_ws/src/rcf_ego_motion/test/golden")
    args = ap.parse_args()
    lines = ["rcf_golden radar_ego 1",
             "params {threshold} {iterations} {min_inliers} {min_inlier_ratio}".format(**PARAMS)]
    n_valid, n_scans = synthetic_scans(lines) if args.synthetic else nuscenes_scans(args, lines)
    # edge cases in both files
    rng = np.random.default_rng(42)
    R = np.eye(2)
    record(lines, "edge_too_few", rng.uniform(5, 40, 4), rng.uniform(-5, 5, 4), np.zeros(4), np.zeros(4),
           1.0, 0.0, np.array([3.4, 0.0]), R, seed=1)
    x, y = rng.uniform(5, 40, 30), rng.uniform(-10, 10, 30)
    vx = rng.uniform(-15, 15, 30)   # every target moving differently: no consistent stationary set
    record(lines, "edge_all_moving", x, y, vx, rng.uniform(-15, 15, 30), 1.0, 0.1, np.array([3.4, 0.0]), R, seed=2)
    out = Path(args.outdir) / ("radar_ego_synthetic.txt" if args.synthetic else "radar_ego_nuscenes.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out}: {n_scans} scans ({n_valid} valid fits) + 2 edge cases, {out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
