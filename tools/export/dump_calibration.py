"""Dump real input frames as NPZ files for ModelOpt AutoCast / quantization calibration (Week 9).

AutoCast decides per node whether FP16 is safe from the value ranges it sees in a reference run.
Without data it uses random inputs, which miss real ranges (0-255 pixels, radar features, BEV
accumulations). This writes one NPZ per frame (keys = ONNX input names, batch dimension 1) into a
directory, the multi-batch format AutoCast accepts with --calibration_data <dir>.

Frames come from the TRAIN split, spread over the whole set (every --stride-th train keyframe), so the
validation frames used for acceptance stay unseen. The output is nuScenes-derived: keep it local
(checkpoints/ is not tracked).

Example (inside the dev container):
    python tools/export/dump_calibration.py --frames 32 --out checkpoints/calib/train32
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "perception"))

from rcf.data.sample_cache import iter_shard, list_shards  # noqa: E402
from rcf.export.deploy_model import MAX_POINTS, pad_points  # noqa: E402
from rcf.models.bev import BevGrid  # noqa: E402
from rcf.train.cache_dataset import collate, record_to_sample  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", default="/datasets/cache/nuscenes_front_trainval_v1")
    ap.add_argument("--frames", type=int, default=32)
    ap.add_argument("--stride", type=int, default=800, help="take every n-th train keyframe (28,130 in total)")
    ap.add_argument("--out", default="checkpoints/calib/train32")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    grid = BevGrid()

    n = seen = truncated = 0
    for shard in list_shards(Path(args.cache)):
        for rec in iter_shard(shard, split="train"):
            seen += 1
            if (seen - 1) % args.stride:
                continue
            batch = collate([record_to_sample(rec, grid, use_image=True)])
            truncated += int(batch["point_mask"].sum()) > MAX_POINTS
            pts, mask = pad_points(batch["points"].float(), batch["point_mask"], MAX_POINTS)
            np.savez(out / f"frame_{n:03d}.npz", image=batch["image"].float().numpy(),
                     K=batch["cam_intrinsic"].float().numpy(), ego_from_cam=batch["ego_from_cam"].float().numpy(),
                     points=pts.numpy(), point_mask=mask.numpy())
            n += 1
            if n >= args.frames:
                break
        if n >= args.frames:
            break
    img = np.load(out / "frame_000.npz")["image"]
    print(f"wrote {n} calibration frames to {out} (every {args.stride}th of {seen} train keyframes scanned, "
          f"{truncated} with truncated radar points); image range {img.min():.0f}..{img.max():.0f}")


if __name__ == "__main__":
    main()
