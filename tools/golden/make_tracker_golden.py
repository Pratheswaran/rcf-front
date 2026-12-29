"""Golden files for the C++ port of the tracker (rcf_tracker, ADR-0007).

Detection sequences go through the Python reference (perception/rcf/track, default TrackerParams = the
configuration chosen in Week 10) and every track's full state is recorded after every step: ID, class,
confirmation, hit/miss/age counters, filter state and covariance, existence log-odds. The C++ test feeds
the same detections and must reproduce IDs and counters exactly and states within 1e-6.

Two files (dataset licence: nuScenes-derived data is never committed):
    test/golden/tracker_synthetic.txt   committed; turning car, crossing truck, pedestrians, cyclist, clutter,
                                        missed detections, objects leaving, mixed 12 Hz / 2 Hz steps
    test/golden/tracker_nuscenes.txt    git-ignored; the deployed model's detections on validation scenes
                                        (checkpoints/track/val_sequences.pkl, odometry frame)

Format:
    rcf_golden tracker 1
    sequence <name> <n_frames>
    frame <t> <n_dets>
    <x y vx vy cls score pos_var vel_var length width height yaw>     (n_dets lines)
    tracks <n>
    <id cls confirmed hits misses age cv logit t x... P...>          (n lines; n_x = 4 (cv) or 5)

Example:
    python tools/golden/make_tracker_golden.py --synthetic
    python tools/golden/make_tracker_golden.py --scenes 3            # local, needs val_sequences.pkl
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "perception"))

from rcf.track import Det, Track, Tracker  # noqa: E402
from rcf.track.ukf import ctrv_f  # noqa: E402

GOLDEN = ROOT / "ros2_ws/src/rcf_tracker/test/golden"


def g(v):
    return f"{v:.17g}"


def write_sequence(lines, name, frames):
    Track._next_id = 1
    trk = Tracker()
    lines.append(f"sequence {name} {len(frames)}")
    n_tracks = 0
    for t, dets in frames:
        lines.append(f"frame {g(t)} {len(dets)}")
        lines += [" ".join(g(v) for v in (d.x, d.y, d.vx, d.vy, d.cls, d.score, d.pos_var, d.vel_var,
                                           d.size[0], d.size[1], d.size[2], d.yaw)) for d in dets]
        tracks = trk.step(t, dets)
        lines.append(f"tracks {len(tracks)}")
        for tr in tracks:
            vals = [tr.id, tr.cls, int(tr.confirmed), tr.hits, tr.misses, tr.age, int(tr.model == "cv"), tr.logit, tr.t]
            lines.append(" ".join(g(v) if isinstance(v, float) else str(v) for v in vals) + " " +
                         " ".join(g(v) for v in tr.kf.x) + " " + " ".join(g(v) for v in tr.kf.P.ravel()))
        n_tracks += len(tracks)
    return n_tracks


def synthetic(lines):
    rng = np.random.default_rng(1229)
    frames, t = [], 0.0
    car = np.array([10.0, -2.0, 9.0, 0.05, 0.12])          # CTRV truth
    truck = np.array([35.0, 15.0, 0.0, -6.0])              # crossing, CV-like truth
    peds = [np.array([12.0, 4.0, 1.0, 0.2]), np.array([20.0, -5.0, -0.8, 0.5])]
    cyc = np.array([25.0, 3.0, 4.0, 0.0])
    for k in range(40):
        dt = 1 / 12 if k % 5 else 0.5                     # mixed step sizes
        t += dt
        car = ctrv_f(car, dt)
        truck[:2] += truck[2:] * dt
        for p in peds:
            p[:2] += p[2:] * dt
        cyc[:2] += cyc[2:] * dt
        dets = []
        if k not in (7, 8, 21):                           # missed detections (car)
            v = car[2] * np.array([np.cos(car[3]), np.sin(car[3])])
            dets.append(Det(car[0] + rng.normal(0, .3), car[1] + rng.normal(0, .3), v[0] + rng.normal(0, .5),
                            v[1] + rng.normal(0, .5), 0, 0.85, 0.09, 0.4, (4.5, 1.9, 1.6), float(car[3])))
        if k < 30:                                        # truck leaves after frame 30
            dets.append(Det(truck[0] + rng.normal(0, .4), truck[1] + rng.normal(0, .4), rng.normal(0, .5),
                            -6 + rng.normal(0, .5), 1, 0.7, 0.3, 1.2, (8.0, 2.5, 3.0), -np.pi / 2))
        for p in peds:
            dets.append(Det(p[0] + rng.normal(0, .2), p[1] + rng.normal(0, .2), p[2] + rng.normal(0, .3),
                            p[3] + rng.normal(0, .3), 2, 0.6, 0.5, 0.6, (0.7, 0.7, 1.7), 0.0))
        if k >= 10:                                       # cyclist appears later
            dets.append(Det(cyc[0] + rng.normal(0, .3), cyc[1] + rng.normal(0, .3), 4 + rng.normal(0, .4),
                            rng.normal(0, .4), 3, 0.5, 0.2, 0.5, (1.8, 0.7, 1.7), 0.0))
        if k % 7 == 3:                                    # clutter
            dets.append(Det(rng.uniform(5, 45), rng.uniform(-15, 15), 0.0, 0.0, int(rng.integers(0, 4)), 0.35,
                            1.0, 2.0, (4.0, 1.8, 1.5), 0.0))
        frames.append((t, dets))
    print("  synthetic: track states recorded", write_sequence(lines, "synthetic", frames))


def real(lines, n_scenes):
    with open(ROOT / "checkpoints/track/val_sequences.pkl", "rb") as f:
        data = pickle.load(f)
    for scene in sorted(data["scenes"])[:n_scenes]:
        frames = []
        for fr in data["scenes"][scene]:
            T = fr["pose_odom"]
            R, tv = T[:2, :2], T[:2, 3]
            d = fr["dets"]
            keep = d[:, 9] >= 0.3 if len(d) else np.zeros(0, bool)
            dets = []
            for row, pv, vv in zip(d[keep], fr["pos_var"][keep], fr["vel_var"][keep]):
                p, v = R @ row[:2] + tv, R @ row[7:9]
                dets.append(Det(float(p[0]), float(p[1]), float(v[0]), float(v[1]), int(row[10]), float(row[9]),
                                float(pv), float(vv), (float(row[4]), float(row[3]), float(row[5])),
                                float(row[6] + np.arctan2(R[1, 0], R[0, 0]))))
            frames.append((fr["t_us"] * 1e-6, dets))
        print(f"  {scene}: track states recorded", write_sequence(lines, scene, frames))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--scenes", type=int, default=3)
    args = ap.parse_args()
    lines = ["rcf_golden tracker 1"]
    if args.synthetic:
        synthetic(lines)
        out = GOLDEN / "tracker_synthetic.txt"
    else:
        real(lines, args.scenes)
        out = GOLDEN / "tracker_nuscenes.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out} ({out.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
