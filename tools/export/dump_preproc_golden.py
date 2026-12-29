"""Golden files for the C++ camera preprocessing on real nuScenes images (Week 9, rcf_fusion_trt).

For --frames validation keyframes (every --stride-th): the original CAM_FRONT JPEG, Pillow's decoded RGB
(H x W x 3 uint8) and Pillow's BILINEAR resize to 800x448 (the deployment preprocessing chosen by
tools/eval/preproc_skew.py). preproc_check compares the node's libjpeg-turbo decode + C++ resize.

nuScenes content: written under checkpoints/ (not tracked), never committed.

Example (inside the dev container):
    python tools/export/dump_preproc_golden.py --frames 20
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "perception"))

from nuscenes.nuscenes import NuScenes  # noqa: E402
from PIL import Image, features  # noqa: E402

from rcf.data.sample_cache import iter_shard, list_shards  # noqa: E402
from rcf.models.camera_lss import IMAGE_SIZE  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", default="/datasets/cache/nuscenes_front_trainval_v1")
    ap.add_argument("--dataroot", default="/datasets/nuscenes")
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--stride", type=int, default=300)
    ap.add_argument("--out", default="checkpoints/golden/preproc")
    args = ap.parse_args()
    nusc = NuScenes("v1.0-trainval", args.dataroot, verbose=False)
    h, w = IMAGE_SIZE
    out = Path(args.out)
    n = count = 0
    for shard in list_shards(Path(args.cache)):
        for rec in iter_shard(shard, split="val"):
            count += 1
            if (count - 1) % args.stride:
                continue
            sd = nusc.get("sample_data", nusc.get("sample", rec.key)["data"]["CAM_FRONT"])
            src = Path(nusc.dataroot) / sd["filename"]
            d = out / f"frame_{n:02d}"
            d.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, d / "image.jpg")
            img = Image.open(src).convert("RGB")
            np.ascontiguousarray(np.asarray(img)).tofile(d / "decoded.bin")
            np.ascontiguousarray(np.asarray(img.resize((w, h), Image.BILINEAR))).tofile(d / "resized.bin")
            (d / "meta.txt").write_text(f"{img.width} {img.height}\n")
            n += 1
            if n >= args.frames:
                break
        if n >= args.frames:
            break
    print(f"wrote {n} frames to {out} (Pillow JPEG: libjpeg-turbo {features.version('libjpeg_turbo')})")


if __name__ == "__main__":
    main()
