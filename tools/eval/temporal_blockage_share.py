#!/usr/bin/env python3
"""Temporal camera-blockage check, step 2 (Step 74b/c): share of "stuck" tiles per frame.

Step 74a (tools/eval/temporal_blockage_study.py) showed that single clean tiles can stay unchanged for seconds
while driving, so a per-tile rule would false-alarm. This study tests a per-frame rule instead:
  stuck tile    change over ~1 s (--lag frames) below T, among tiles that carry information
                (tile mean grey within [--dark, --bright]; clipped sky or black areas cannot show change)
  share         stuck tiles / all tiles in that frame
on moving frames only (speed > --min-speed), for clean frames and (unless --clean-only) the same frames with the
TC-CAM-02 blockage at severity 4 (35 %) and 5 (50 %), static and with sensor noise (sigma 2 grey levels).

Sources:
  default        nuScenes-mini CAM_FRONT sweeps (~12 Hz, --lag 12), speed from ego poses
  --disk-keyframes  every CAM_FRONT keyframe image on disk (trainval: 2 Hz, use --lag 2), assigned to scenes by log
                 and time from the small metadata tables, speed from the CAN pose stream (scenes without CAN are
                 skipped). Avoids loading the multi-GB sample_data / ego_pose tables.
Writes the JSON given by --out.
Examples (dev container):
  python tools/eval/temporal_blockage_share.py
  python tools/eval/temporal_blockage_share.py --version v1.0-trainval --disk-keyframes --lag 2 --clean-only \
      --out outputs/eval/temporal_blockage_share_trainval.json
"""
import argparse
import bisect
import json
from pathlib import Path

import numpy as np
from PIL import Image

from rcf.corruptions import apply

TILES = (8, 14)
TS = (0.5, 1.0, 1.5, 2.0)
SHARES = (0.10, 0.15, 0.20)


def grey_grid(img_chw):
    g = img_chw.astype(np.int64).sum(axis=0)
    return g.reshape(112, 4, 200, 4).sum(axis=(1, 3)) / 48.0


def tiles(x, op):
    th, tw = x.shape[0] // TILES[0], x.shape[1] // TILES[1]
    t = x[:th * TILES[0], :tw * TILES[1]].reshape(TILES[0], th, TILES[1], tw)
    return op(t)


def blockage(sev, seed):
    z = np.zeros((3, 448, 800), np.uint8)
    o0 = apply({"image": z}, "cam_blockage", sev, np.random.default_rng(seed))["image"].astype(np.float32)
    o1 = apply({"image": z + 255}, "cam_blockage", sev, np.random.default_rng(seed))["image"].astype(np.float32)
    return np.clip(1.0 - (o1 - o0) / 255.0, 0, 1).mean(axis=0), o0


def longest_run(flags):
    best = run = 0
    for f in flags:
        run = run + 1 if f else 0
        best = max(best, run)
    return best


def load(root, version, name):
    return json.loads((root / version / f"{name}.json").read_text())


def sweeps_from_metadata(root, version):
    """(scene name, [(path, t, speed)]) per scene from sample_data + ego_pose (small versions only)."""
    sd = load(root, version, "sample_data")
    pose = {p["token"]: p["translation"][:2] for p in load(root, version, "ego_pose")}
    scene_of = {s["token"]: s["scene_token"] for s in load(root, version, "sample")}
    names = {s["token"]: s["name"] for s in load(root, version, "scene")}
    cam = {r["token"]: r for r in sd if "/CAM_FRONT/" in r["filename"]}
    for head in [r for r in cam.values() if not r["prev"]]:
        out, r, prev = [], head, None
        while r is not None:
            t, xy = r["timestamp"] * 1e-6, np.array(pose[r["ego_pose_token"]])
            v = float(np.linalg.norm(xy - prev[1]) / max(t - prev[0], 1e-3)) if prev else 0.0
            out.append((root / r["filename"], t, v))
            prev, r = (t, xy), cam.get(r["next"])
        yield names.get(scene_of.get(head["sample_token"], ""), head["token"][:6]), out


def keyframes_from_disk(root, version, can_dir):
    """(scene name, [(path, t, speed)]) for every CAM_FRONT image on disk, speed from CAN pose."""
    logfile = {l["token"]: l["logfile"] for l in load(root, version, "log")}
    ts = {s["token"]: s["timestamp"] for s in load(root, version, "sample")}
    ranges = {}
    for sc in load(root, version, "scene"):
        ranges.setdefault(logfile[sc["log_token"]], []).append(
            (ts[sc["first_sample_token"]] - 200_000, ts[sc["last_sample_token"]] + 200_000, sc["name"]))
    per_scene = {}
    for f in (root / "samples" / "CAM_FRONT").glob("*.jpg"):
        log, _, stamp = f.stem.split("__")
        stamp = int(stamp)
        for t0, t1, name in ranges.get(log, ()):
            if t0 <= stamp <= t1:
                per_scene.setdefault(name, []).append((stamp, f))
                break
    for name in sorted(per_scene):
        cp = Path(can_dir) / f"{name}_pose.json"
        if not cp.exists():
            continue
        msgs = json.loads(cp.read_text())
        ut = [m["utime"] for m in msgs]
        out = []
        for stamp, f in sorted(per_scene[name]):
            i = min(max(bisect.bisect_left(ut, stamp), 0), len(ut) - 1)
            v = float(msgs[i]["vel"][0]) if abs(ut[i] - stamp) < 100_000 else 0.0
            out.append((f, stamp * 1e-6, v))
        yield name, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/datasets/nuscenes")
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--can", default="/datasets/nuscenes/can_bus")
    ap.add_argument("--disk-keyframes", action="store_true")
    ap.add_argument("--lag", type=int, default=12)
    ap.add_argument("--min-speed", type=float, default=2.0)
    ap.add_argument("--dark", type=float, default=10.0)
    ap.add_argument("--bright", type=float, default=245.0)
    ap.add_argument("--noise", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--clean-only", action="store_true")
    ap.add_argument("--out", default="outputs/eval/temporal_blockage_share.json")
    a = ap.parse_args()
    root = Path(a.root)
    source = keyframes_from_disk(root, a.version, a.can) if a.disk_keyframes else sweeps_from_metadata(root, a.version)
    masks = {} if a.clean_only else {sev: blockage(sev, a.seed) for sev in (4, 5)}
    variants = ["clean"] + [f"sev{s}_{k}" for s in masks for k in ("static", "noisy")]
    rng = np.random.default_rng(1)
    share = {v: {T: [] for T in TS} for v in variants}
    seg_id, scene_ids, seg = [], [], 0
    for name, frames in source:
        hist = {v: [] for v in variants}
        was_moving = False
        for path, t, speed in frames:
            if not path.exists():
                hist = {v: [] for v in variants}; was_moving = False; continue
            img = np.asarray(Image.open(path).convert("RGB").resize((800, 448), Image.BILINEAR)).transpose(2, 0, 1)
            f = img.astype(np.float32)
            ims = {"clean": img}
            for sev, (m, dirt) in masks.items():
                ims[f"sev{sev}_static"] = np.clip(f * (1 - m) + dirt, 0, 255).astype(np.uint8)
                ims[f"sev{sev}_noisy"] = np.clip(f * (1 - m) + dirt + rng.normal(0, a.noise, f.shape) * m,
                                                 0, 255).astype(np.uint8)
            for v, im in ims.items():
                hist[v].append(grey_grid(im)); hist[v] = hist[v][-(a.lag + 1):]
            moving = speed > a.min_speed and len(hist["clean"]) > a.lag
            if moving:
                if not was_moving:
                    seg += 1
                for v in variants:
                    dK = tiles(np.abs(hist[v][-1] - hist[v][0]), lambda x: x.mean(axis=(1, 3)))
                    mean = tiles(hist[v][-1], lambda x: x.mean(axis=(1, 3)))
                    info = (mean >= a.dark) & (mean <= a.bright)
                    for T in TS:
                        share[v][T].append(float(((dK < T) & info).mean()))
                seg_id.append(seg); scene_ids.append(name)
            was_moving = moving
    seg_id, scene_ids = np.array(seg_id), np.array(scene_ids)
    n_sc = len(set(scene_ids.tolist()))
    res = {"source": "disk keyframes" if a.disk_keyframes else "sweeps", "version": a.version,
           "moving_frames": int(len(seg_id)), "scenes": n_sc, "lag_frames": a.lag,
           "informative_grey": [a.dark, a.bright]}
    for sev in masks:
        res[f"coverage_sev{sev}"] = round(float(masks[sev][0].mean()), 3)
    print(f"{len(seg_id)} moving frames in {n_sc} scenes ({res['source']}, {a.version}, lag {a.lag})"
          + "".join(f"; sev{s} covers {res[f'coverage_sev{s}']:.2f}" for s in masks))
    print(f"{'T':>4} {'clean max':>10} {'clean p99.9':>12} " + " ".join(f"{v + ' min':>16}" for v in variants[1:]))
    for T in TS:
        c = np.array(share["clean"][T])
        row = {"clean_max": round(float(c.max()), 3), "clean_p99.9": round(float(np.percentile(c, 99.9)), 3),
               "clean_p99": round(float(np.percentile(c, 99)), 3)}
        for v in variants[1:]:
            row[f"{v}_min"] = round(float(np.min(share[v][T])), 3)
            row[f"{v}_p1"] = round(float(np.percentile(share[v][T], 1)), 3)
        row["clean_max_per_scene"] = {s: round(float(c[scene_ids == s].max()), 3) for s in sorted(set(scene_ids.tolist()))}
        row["clean_longest_run_frames_at_or_above_share"] = {
            str(S): max(longest_run(c[seg_id == g] >= S) for g in set(seg_id.tolist())) for S in SHARES}
        row["clean_frames_at_or_above_share"] = {str(S): int((c >= S).sum()) for S in SHARES}
        res[f"T_{T}"] = row
        print(f"{T:>4} {row['clean_max']:>10} {row['clean_p99.9']:>12} "
              + " ".join(f"{row[v + '_min']:>16}" for v in variants[1:])
              + f"   clean longest run >= share {row['clean_longest_run_frames_at_or_above_share']}"
              + f", frames >= share {row['clean_frames_at_or_above_share']}")
    top = sorted(res["T_1.0"]["clean_max_per_scene"].items(), key=lambda kv: -kv[1])[:8]
    print(f"highest clean share per scene at T=1.0 ({len(top)} of {n_sc}): " + ", ".join(f"{s} {v}" for s, v in top))
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
