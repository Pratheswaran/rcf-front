"""Golden files for the C++ port of the radar input features (rcf_radar_preproc radar_features).

Each case: several radar scans (newest first, including scans AFTER the reference time, which causal
selection must skip), the reference time and ego pose (the camera image), and the Python reference
output: rcf.data.radar_features.select_causal + build_radar_features (= training cache recipe at causal
selection). The C++ test must select the same scans and match every feature within 1e-4.

Two files (dataset licence: nuScenes-derived data is never committed):
    test/golden/radar_features_synthetic.txt   committed; random scans and poses          (--synthetic)
    test/golden/radar_features_nuscenes.txt    git-ignored; real validation keyframes     (default)

Format:
    rcf_golden radar_features 1
    case <name> <n_scans> <max_scans> <ref_us> <world_from_ref 16>
    scan <n_points> <timestamp_us> <ego_from_radar 16> <world_from_ego 16>
    <x y z rcs vx_comp vy_comp dyn_prop>         (n_points lines)
    expect <n_selected> <n>
    <x y z rcs vx vy age dyn_prop>               (n lines)

Example (inside the dev container):
    python tools/golden/make_radar_features_golden.py --synthetic
    python tools/golden/make_radar_features_golden.py --frames 20     # needs nuScenes trainval (local)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "perception"))

from rcf.data.nuscenes_front import RADAR_FIELDS  # noqa: E402
from rcf.data.radar_accum import RadarSweep  # noqa: E402
from rcf.data.radar_features import build_radar_features, select_causal  # noqa: E402

F = {n: i for i, n in enumerate(RADAR_FIELDS)}
GOLDEN = Path(__file__).resolve().parents[2] / "ros2_ws/src/rcf_radar_preproc/test/golden"
MAX_SCANS = 5


def mat(m):
    return " ".join(f"{v:.17g}" for v in np.asarray(m).ravel())


def write_case(lines, name, sweeps, world_from_ref, ref_us):
    sel = select_causal([s.timestamp_us for s in sweeps], ref_us, MAX_SCANS)
    out = build_radar_features([sweeps[i] for i in sel], world_from_ref, ref_us)
    lines.append(f"case {name} {len(sweeps)} {MAX_SCANS} {int(ref_us)} {mat(world_from_ref)}")
    for sw in sweeps:
        lines.append(f"scan {len(sw.points)} {int(sw.timestamp_us)} {mat(sw.ego_from_radar)} {mat(sw.world_from_ego)}")
        cols = [F["x"], F["y"], F["z"], F["rcs"], F["vx_comp"], F["vy_comp"], F["dyn_prop"]]
        lines += [" ".join(f"{p[c]:.17g}" for c in cols) for p in sw.points]
    lines.append(f"expect {len(sel)} {len(out)}")
    lines += [" ".join(f"{v:.9g}" for v in row) for row in out]
    return len(sel), len(out)


def planar(x, y, yaw, z=0.0):
    m = np.eye(4)
    m[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
    m[:3, 3] = [x, y, z]
    return m


def synthetic(lines):
    rng = np.random.default_rng(29)
    mount = planar(3.41, 0.02, 0.0035, 0.5)
    for c in range(6):
        v, r, yaw0 = rng.uniform(0, 15), rng.uniform(-0.4, 0.4), rng.uniform(-np.pi, np.pi)
        x0, y0 = rng.uniform(-500, 500, 2)                     # map-frame offsets like real logs
        n_scans = 7
        t_new = 1_533_000_000_000_000 + c * 10_000_000
        sweeps = []
        for k in range(n_scans):                               # newest first, 13 Hz
            t = t_new - k * 77_000
            dt = (t - t_new) * 1e-6
            yaw = yaw0 + r * dt
            pose = planar(x0 + v * dt * np.cos(yaw), y0 + v * dt * np.sin(yaw), yaw)
            n = int(rng.integers(0, 60)) if c != 5 else (0 if k == 2 else 40)   # case 5: an empty scan
            pts = np.zeros((n, len(RADAR_FIELDS)))
            pts[:, F["x"]] = rng.uniform(1, 80, n)
            pts[:, F["y"]] = rng.uniform(-30, 30, n)
            pts[:, F["z"]] = rng.uniform(-0.5, 1.5, n)
            pts[:, F["rcs"]] = rng.uniform(-10, 30, n)
            pts[:, F["vx_comp"]] = rng.normal(0, 3, n)
            pts[:, F["vy_comp"]] = rng.normal(0, 1, n)
            pts[:, F["dyn_prop"]] = rng.integers(0, 7, n)
            sweeps.append(RadarSweep(pts, t, mount, pose))
        ref = t_new - int(rng.integers(0, 77_000))               # image between the two newest scans
        if c == 4:
            ref = t_new + 10_000                               # image after the newest scan: all usable
        dt = (ref - t_new) * 1e-6
        yaw = yaw0 + r * dt
        world_from_ref = planar(x0 + v * dt * np.cos(yaw), y0 + v * dt * np.sin(yaw), yaw)
        print(f"  synthetic_{c}: selected/points", write_case(lines, f"synthetic_{c}", sweeps, world_from_ref, ref))


def real(lines, frames, stride):
    from nuscenes.nuscenes import NuScenes

    from rcf.data.nuscenes_front import RADAR, load_front_sample
    from rcf.data.sample_cache import iter_shard, list_shards
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
    from radar_skew import sweeps_from

    nusc = NuScenes("v1.0-trainval", "/datasets/nuscenes", verbose=False)
    n = count = 0
    for shard in list_shards(Path("/datasets/cache/nuscenes_front_trainval_v1")):
        for rec in iter_shard(shard, split="val"):
            count += 1
            if (count - 1) % stride:
                continue
            fs = load_front_sample(nusc, rec.key)
            key = nusc.get("sample_data", nusc.get("sample", rec.key)["data"][RADAR])
            sweeps = sweeps_from(nusc, key, MAX_SCANS + 2)      # keyframe scan (usually after the image) + older
            print(f"  frame_{n:02d}: selected/points", write_case(lines, f"frame_{n:02d}", sweeps,
                                                                  fs.world_from_ego_cam, fs.cam_timestamp_us))
            n += 1
            if n >= frames:
                return
        

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--stride", type=int, default=300)
    args = ap.parse_args()
    lines = ["rcf_golden radar_features 1"]
    if args.synthetic:
        synthetic(lines)
        out = GOLDEN / "radar_features_synthetic.txt"
    else:
        real(lines, args.frames, args.stride)
        out = GOLDEN / "radar_features_nuscenes.txt"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out} ({out.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
