"""Derive a training cache whose radar uses CAUSAL scan selection (Week 9, train/deploy consistency).

The original cache took the nuScenes keyframe radar scan + 4 older scans; the keyframe scan is ~36 ms
AFTER the camera image in 98% of frames (tools/eval/radar_skew.py), which a live system never has
(causal selection costs the frozen model -0.50 mAP pt). This copies every record of the source cache and
replaces only the radar array with causal radar: the newest scan at or before the image + 4 older,
built with the same recipe (rcf.data.radar_features, = the original cache recipe, verified diff 0).
Image, labels, depth and box_radar_pts (used for the label-validity mask) are kept unchanged, so models
trained or evaluated on either cache are scored against identical ground truth.

Example (inside the dev container, writable datasets mount):
    python tools/data/derive_causal_cache.py --src /datasets/cache/nuscenes_front_trainval_v1 \
        --out /datasets_rw/cache/nuscenes_front_trainval_v1_causal
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "perception"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from nuscenes.nuscenes import NuScenes  # noqa: E402

from rcf.data.nuscenes_front import RADAR, load_front_sample  # noqa: E402
from rcf.data.radar_features import build_radar_features  # noqa: E402
from rcf.data.sample_cache import CacheRecord, ShardWriter, list_shards, iter_shard  # noqa: E402
from radar_skew import sweeps_from  # noqa: E402

N_SCANS = 5


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", default="/datasets/cache/nuscenes_front_trainval_v1")
    ap.add_argument("--out", default="/datasets_rw/cache/nuscenes_front_trainval_v1_causal")
    ap.add_argument("--dataroot", default="/datasets/nuscenes")
    ap.add_argument("--samples-per-shard", type=int, default=500)
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")

    t0 = time.time()
    nusc = NuScenes("v1.0-trainval", args.dataroot, verbose=False)
    src_meta = json.loads((src / "index.json").read_text())["meta"]
    n = shifted = fewer = 0
    pts_src, pts_new = [], []
    with ShardWriter(out, args.samples_per_shard) as writer:
        for shard in list_shards(src):
            for rec in iter_shard(shard):
                fs = load_front_sample(nusc, rec.key)
                key = nusc.get("sample_data", nusc.get("sample", rec.key)["data"][RADAR])
                sd = key
                while sd["timestamp"] > fs.cam_timestamp_us and sd["prev"]:
                    sd = nusc.get("sample_data", sd["prev"])
                shifted += int(sd["token"] != key["token"])
                sweeps = sweeps_from(nusc, sd, N_SCANS)
                fewer += int(len(sweeps) < N_SCANS)
                radar = build_radar_features(sweeps, fs.world_from_ego_cam, fs.cam_timestamp_us)
                pts_src.append(len(rec.arrays["radar"]))
                pts_new.append(len(radar))
                arrays = dict(rec.arrays)
                arrays["radar"] = radar
                meta = {**rec.meta, "radar_selection": "causal"}
                writer.write(CacheRecord(rec.key, rec.jpeg, arrays, meta))
                n += 1
                if n % 2000 == 0:
                    print(f"  {n} samples ({time.time() - t0:.0f} s)", flush=True)
        writer.close(extra_meta={"config": {**src_meta.get("config", {}), "radar_selection": "causal",
                                            "derived_from": str(src)}})
    size = sum(f.stat().st_size for f in out.glob("*.tar"))
    print(f"\nwrote {n} samples to {out} ({size / 1e9:.2f} GB) in {time.time() - t0:.0f} s")
    print(f"  causal selection changed the newest scan in {shifted} samples ({100 * shifted / n:.1f}%); "
          f"fewer than {N_SCANS} scans available in {fewer}")
    print(f"  radar points per sample: source mean {np.mean(pts_src):.1f}, causal mean {np.mean(pts_new):.1f}")


if __name__ == "__main__":
    main()
