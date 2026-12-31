#!/usr/bin/env python3
"""Data before thresholds for a temporal camera-blockage check (Step 74a; open item from Step 65: 50 % blockage
not detected by the per-frame checks).

Idea: while the car moves, the scene in every image tile changes over time; a tile covered by mud or snow does
not. For every CAM_FRONT sweep of nuScenes-mini (full rate, ~12 Hz) on the monitor's own block-grey grid
(800x448 -> 4x4 blocks -> 8 x 14 tiles, as rcf.monitor.camera_health):
  d1   mean |grey change| of a tile against the previous frame
  dK   mean |grey change| against the frame about 1 s earlier (--lag frames)
only on frames where the ego moves faster than --min-speed (from ego poses). The same frames with the
TC-CAM-02 severity-5 blockage (50 %, static, same seed every frame as tools/replay/inject_faults.py), without and
with per-frame sensor noise (sigma 2 grey levels, a real covered lens is not perfectly constant).
Reports the distributions, the longest run of a clean tile below candidate thresholds, and the largest share of
clean tiles below them in one frame. Writes outputs/eval/temporal_blockage_study.json.
Example (dev container): python tools/eval/temporal_blockage_study.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from rcf.corruptions import apply

TILES = (8, 14)


def grey_grid(img_chw: np.ndarray) -> np.ndarray:
    g = img_chw.astype(np.int64).sum(axis=0)                     # same block grid as rcf.monitor
    return g.reshape(112, 4, 200, 4).sum(axis=(1, 3)) / 48.0


def tile_mean_abs(diff: np.ndarray) -> np.ndarray:
    th, tw = diff.shape[0] // TILES[0], diff.shape[1] // TILES[1]
    t = np.abs(diff[:th * TILES[0], :tw * TILES[1]]).reshape(TILES[0], th, TILES[1], tw)
    return t.mean(axis=(1, 3))


def blockage_model(seed: int):
    """Mask and dirt of the severity-5 blockage at 800x448 (same seed -> same pattern for any image)."""
    z = np.zeros((3, 448, 800), np.uint8)
    out0 = apply({"image": z}, "cam_blockage", 5, np.random.default_rng(seed))["image"].astype(np.float32)
    out1 = apply({"image": z + 255}, "cam_blockage", 5, np.random.default_rng(seed))["image"].astype(np.float32)
    mask = np.clip(1.0 - (out1 - out0) / 255.0, 0, 1).mean(axis=0)
    return mask, out0


def runs_below(x: np.ndarray, thr: float) -> int:
    """x (frames, tiles): longest run of consecutive frames below thr for any tile."""
    best = 0
    run = np.zeros(x.shape[1], int)
    for row in x:
        run = np.where(row < thr, run + 1, 0)
        best = max(best, int(run.max()))
    return best


def q(x, ps=(0.01, 0.1, 1, 5, 50)):
    return {f"p{p}": round(float(np.percentile(x, p)), 3) for p in ps} if len(x) else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/datasets/nuscenes")
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--lag", type=int, default=12, help="frames (~1 s at 12 Hz)")
    ap.add_argument("--min-speed", type=float, default=2.0, help="m/s")
    ap.add_argument("--noise", type=float, default=2.0, help="sensor noise on the covered area, grey levels")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="outputs/eval/temporal_blockage_study.json")
    a = ap.parse_args()
    root = Path(a.root)
    sd = json.loads((root / a.version / "sample_data.json").read_text())
    pose = {p["token"]: p for p in json.loads((root / a.version / "ego_pose.json").read_text())}
    cam = {r["token"]: r for r in sd if "/CAM_FRONT/" in r["filename"]}
    mask, dirt = blockage_model(a.seed)
    m_blocks = mask.reshape(112, 4, 200, 4).mean(axis=(1, 3))
    th, tw = 112 // TILES[0], 200 // TILES[1]
    tile_cov = m_blocks[:th * TILES[0], :tw * TILES[1]].reshape(TILES[0], th, TILES[1], tw).mean(axis=(1, 3))
    blocked = tile_cov > 0.95
    rng = np.random.default_rng(1)
    clean = {"d1": [], "dK": []}
    blk = {k: {"d1": [], "dK": []} for k in ("static", "noisy")}
    scenes, moving = 0, 0
    for head in [r for r in cam.values() if not r["prev"]]:
        scenes += 1
        hist = {"clean": [], "static": [], "noisy": []}
        r, prev_t, prev_xy = head, None, None
        while r is not None:
            p = root / r["filename"]
            if not p.exists():
                hist = {k: [] for k in hist}
                r, prev_t = cam.get(r["next"]), None
                continue
            img = np.asarray(Image.open(p).convert("RGB").resize((800, 448), Image.BILINEAR)).transpose(2, 0, 1)
            f = img.astype(np.float32)
            imgs = {"clean": img,
                    "static": np.clip(f * (1 - mask) + dirt, 0, 255).astype(np.uint8),
                    "noisy": np.clip(f * (1 - mask) + dirt + rng.normal(0, a.noise, f.shape) * mask, 0, 255)
                    .astype(np.uint8)}
            t, xy = r["timestamp"] * 1e-6, np.array(pose[r["ego_pose_token"]]["translation"][:2])
            speed = np.linalg.norm(xy - prev_xy) / max(t - prev_t, 1e-3) if prev_t is not None else 0.0
            prev_t, prev_xy = t, xy
            for k, im in imgs.items():
                hist[k].append(grey_grid(im))
                hist[k] = hist[k][-(a.lag + 1):]
            if speed > a.min_speed and len(hist["clean"]) > a.lag:
                moving += 1
                for k in hist:
                    d1 = tile_mean_abs(hist[k][-1] - hist[k][-2])
                    dK = tile_mean_abs(hist[k][-1] - hist[k][0])
                    if k == "clean":
                        clean["d1"].append(d1.ravel()); clean["dK"].append(dK.ravel())
                    else:
                        blk[k]["d1"].append(d1[blocked]); blk[k]["dK"].append(dK[blocked])
            elif speed <= a.min_speed:
                for k in ("d1", "dK"):        # standstill breaks the run (counted only while moving)
                    if clean[k] and not (isinstance(clean[k][-1], str)):
                        clean[k].append("break")
            r = cam.get(r["next"])
        for k in ("d1", "dK"):
            clean[k].append("break")

    def frames(lst):                       # split at breaks -> list of (frames, tiles) arrays
        segs, cur = [], []
        for x in lst:
            if isinstance(x, str):
                if cur:
                    segs.append(np.array(cur)); cur = []
            else:
                cur.append(x)
        if cur:
            segs.append(np.array(cur))
        return segs

    res = {"scenes": scenes, "moving_frames": moving, "blocked_tiles": int(blocked.sum()), "tiles": int(blocked.size),
           "lag_frames": a.lag, "min_speed_mps": a.min_speed, "noise": a.noise}
    print(f"{scenes} scenes, {moving} moving frames; blockage covers {blocked.sum()} of {blocked.size} tiles fully")
    for k in ("d1", "dK"):
        segs = frames(clean[k])
        allc = np.concatenate([s.ravel() for s in segs])
        rows = np.concatenate(segs).reshape(-1, *TILES)
        res[f"clean_{k}"] = q(allc)
        res[f"clean_{k}_row_p0.1"] = [round(float(np.percentile(rows[:, i], 0.1)), 3) for i in range(TILES[0])]
        print(f"clean {k}: " + "  ".join(f"{p} {v}" for p, v in res[f'clean_{k}'].items())
              + "   | p0.1 by tile row (top->bottom): " + " ".join(f"{v}" for v in res[f'clean_{k}_row_p0.1']))
        for b in ("static", "noisy"):
            x = np.concatenate(blk[b][k])
            res[f"blocked_{b}_{k}"] = {"max": round(float(x.max()), 3), "p99.9": round(float(np.percentile(x, 99.9)), 3),
                                       "median": round(float(np.median(x)), 3)}
            print(f"  blocked ({b}) {k}: median {res[f'blocked_{b}_{k}']['median']}, p99.9 "
                  f"{res[f'blocked_{b}_{k}']['p99.9']}, max {res[f'blocked_{b}_{k}']['max']}")
        for thr in (0.5, 1.0, 1.5, 2.0, 3.0):
            longest = max(runs_below(s, thr) for s in segs)
            share = max(float((s < thr).mean(axis=1).max()) for s in segs)
            res[f"clean_{k}_below_{thr}"] = {"longest_run_frames": longest, "max_share_of_tiles_in_one_frame": round(share, 3)}
            print(f"  clean {k} < {thr}: longest run {longest} frames, max share of tiles in one frame {share:.3f}")
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
