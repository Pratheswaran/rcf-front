"""Write golden input/output files for the C++ port of multi-scan radar accumulation (ADR-0007).

Each case holds up to 5 radar scans (points, compensated velocities, timestamp, mounting, ego pose), the
camera's ego pose and timestamp, and the Python reference output (perception/rcf/data/radar_accum.py,
accumulate) for the three modes none / ego / ego+velocity. The C++ test must match within 1e-4 m.

Two files (dataset licence: nuScenes-derived data is never committed):
    test/golden/radar_accum_synthetic.txt   committed; random scans with realistic map-frame poses
    test/golden/radar_accum_nuscenes.txt    git-ignored; nuScenes-mini keyframes (5 scans each)

Format:
    rcf_golden radar_accum 1
    case <name> <n_scans> <n_modes> <cam_timestamp_us> <world_from_ego_cam 16 values>
    scan <n_points> <timestamp_us> <ego_from_radar 16> <world_from_ego 16>
    <x> <y> <z> <vx_comp> <vy_comp>                (n_points lines)
    expect <mode 0=none 1=ego 2=ego+velocity> <n>
    <x> <y> <z> <age_s>                             (n lines)

Example (inside the dev container):
    python tools/golden/make_radar_accum_golden.py               # nuScenes-mini (local only)
    python tools/golden/make_radar_accum_golden.py --synthetic   # committed CI file
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "perception"))

from rcf.data.radar_accum import MODES, RadarSweep, _VX, _VY, accumulate  # noqa: E402

N_FIELDS = 18


def fmt(v):
    return f"{v:.12g}"


def mat(m):
    return " ".join(fmt(v) for v in np.asarray(m).ravel())


def write_case(lines, name, sweeps, world_from_ego_cam, cam_ts):
    lines.append(f"case {name} {len(sweeps)} {len(MODES)} {int(cam_ts)} {mat(world_from_ego_cam)}")
    for sw in sweeps:
        lines.append(f"scan {len(sw.points)} {int(sw.timestamp_us)} {mat(sw.ego_from_radar)} {mat(sw.world_from_ego)}")
        lines += [" ".join(fmt(v) for v in (p[0], p[1], p[2], p[_VX], p[_VY])) for p in sw.points]
    n = 0
    for k, mode in enumerate(MODES):
        xyz, age = accumulate(sweeps, world_from_ego_cam, cam_ts, mode)
        lines.append(f"expect {k} {len(xyz)}")
        lines += [" ".join(fmt(v) for v in (*p, a)) for p, a in zip(xyz, age)]
        n += len(xyz)
    return n


def pose(x, y, yaw, z=0.0):
    T = np.eye(4)
    T[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
    T[:3, 3] = [x, y, z]
    return T


def synthetic_cases(lines, count=12):
    rng = np.random.default_rng(0)
    total = 0
    for c in range(count):
        mount = pose(3.41, rng.normal(0, 0.05), rng.normal(0, 0.02), 0.5)
        x0, y0, yaw0 = rng.uniform(300, 2000), rng.uniform(600, 1800), rng.uniform(-np.pi, np.pi)
        speed, yaw_rate = rng.uniform(0, 15), rng.normal(0, 0.2)
        cam_ts = int(1.53e15 + rng.integers(0, 10 ** 9))
        sweeps = []
        for k in range(int(rng.integers(1, 6))):                    # 1-5 scans, ~13 Hz, newest first
            ts = cam_ts - int(rng.uniform(0, 0.04) * 1e6) - k * 77000
            dt = (ts - cam_ts) * 1e-6
            yaw = yaw0 + yaw_rate * dt
            pts = np.zeros((int(rng.integers(0, 80)), N_FIELDS))
            pts[:, 0], pts[:, 1] = rng.uniform(1, 60, len(pts)), rng.uniform(-25, 25, len(pts))
            pts[:, _VX], pts[:, _VY] = rng.normal(0, 4, len(pts)), rng.normal(0, 1, len(pts))
            sweeps.append(RadarSweep(pts, ts, mount, pose(x0 + speed * dt * np.cos(yaw),
                                                           y0 + speed * dt * np.sin(yaw), yaw)))
        total += write_case(lines, f"synthetic_{c:02d}", sweeps, pose(x0, y0, yaw0), cam_ts)
    return count, total


def nuscenes_cases(lines, dataroot, version, scenes, every):
    from nuscenes.nuscenes import NuScenes

    from rcf.data.nuscenes_front import _ego_pose
    from rcf.data.radar_accum import load_radar_sweeps
    nusc = NuScenes(version=version, dataroot=dataroot, verbose=False)
    n_cases = total = 0
    for name in scenes:
        scene = next(s for s in nusc.scene if s["name"] == name)
        token, k = scene["first_sample_token"], 0
        while token:
            sample = nusc.get("sample", token)
            if k % every == 0:
                cam_sd = nusc.get("sample_data", sample["data"]["CAM_FRONT"])
                world_from_ego_cam, _ = _ego_pose(nusc, cam_sd)
                sweeps = load_radar_sweeps(nusc, token, 5)
                total += write_case(lines, f"{name}_{k:02d}", sweeps, world_from_ego_cam, cam_sd["timestamp"])
                n_cases += 1
            token, k = sample["next"], k + 1
        print(f"  {name}: {k} samples")
    return n_cases, total


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataroot", default="/datasets/nuscenes")
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--scenes", nargs="+", default=["scene-0061", "scene-0103"])
    ap.add_argument("--every", type=int, default=4, help="use every n-th keyframe")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--outdir", default="ros2_ws/src/rcf_radar_preproc/test/golden")
    args = ap.parse_args()
    lines = ["rcf_golden radar_accum 1"]
    if args.synthetic:
        n_cases, total = synthetic_cases(lines)
    else:
        n_cases, total = nuscenes_cases(lines, args.dataroot, args.version, args.scenes, args.every)
    out = Path(args.outdir) / ("radar_accum_synthetic.txt" if args.synthetic else "radar_accum_nuscenes.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out}: {n_cases} cases, {total} output points (3 modes), {out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
