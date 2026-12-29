"""Golden files for the C++ TensorRT runtime (Week 9, rcf_fusion_trt).

Runs the Python TensorRT runtime (tools/export/verify_trt.py: TrtRunner) on --frames real validation
keyframes and writes, per frame, every input and output tensor as raw little-endian float32 .bin plus a
manifest.txt ("name role d0 d1 ..."), plus the Python decoder's detections of those outputs
(decoded.bin: K x 11 float32 x y z w l h yaw vx vy score label; decoded.txt: K). The C++ runtime must
reproduce the outputs from the same inputs with the same engine, and the C++ decoder the detections
(ros2_ws/src/rcf_fusion_trt: trt_parity).

nuScenes-derived: written under checkpoints/ (not tracked), never committed.

Example (inside the dev container):
    python tools/export/dump_trt_golden.py --engine checkpoints/engines/rcf_fusion_v0.2_fp16conv.plan
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "perception"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rcf.data.sample_cache import iter_shard, list_shards  # noqa: E402
from rcf.export.deploy_model import MAX_POINTS  # noqa: E402
from rcf.models.bev import BevGrid  # noqa: E402
from rcf.models.centerpoint_head import decode  # noqa: E402
from rcf.train.cache_dataset import collate, record_to_sample  # noqa: E402
from verify_trt import TrtRunner, deploy_inputs  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--engine", required=True)
    ap.add_argument("--cache", default="/datasets/cache/nuscenes_front_trainval_v1")
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--stride", type=int, default=500, help="every n-th val keyframe")
    ap.add_argument("--out", default="checkpoints/golden/fusion_trt")
    args = ap.parse_args()
    out = Path(args.out)
    runner = TrtRunner(Path(args.engine))
    grid = BevGrid()

    n = count = 0
    for shard in list_shards(Path(args.cache)):
        for rec in iter_shard(shard, split="val"):
            count += 1
            if (count - 1) % args.stride:
                continue
            batch = collate([record_to_sample(rec, grid, use_image=True)])
            inp = deploy_inputs(batch, MAX_POINTS)
            runner.set_inputs(inp)
            runner.run()
            d = out / f"frame_{n:02d}"
            d.mkdir(parents=True, exist_ok=True)
            lines = []
            tensors = {**{k: (v, "input") for k, v in inp.items()},
                       "heatmap": (runner.bufs["heatmap"].float().cpu(), "output"),
                       "regression": (runner.bufs["regression"].float().cpu(), "output")}
            for name, (t, role) in tensors.items():
                a = np.ascontiguousarray(t.numpy().astype("<f4"))
                a.tofile(d / f"{name}.bin")
                lines.append(" ".join([name, role] + [str(s) for s in a.shape]))
            (d / "manifest.txt").write_text("\n".join(lines) + "\n")
            det = decode(tensors["heatmap"][0], tensors["regression"][0], grid)[0].astype("<f4")
            np.ascontiguousarray(det).tofile(d / "decoded.bin")
            (d / "decoded.txt").write_text(f"{len(det)}\n")
            n += 1
            if n >= args.frames:
                break
        if n >= args.frames:
            break
    print(f"wrote {n} golden frames to {out} (engine {args.engine})")


if __name__ == "__main__":
    main()
