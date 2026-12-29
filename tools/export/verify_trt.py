"""Verify a TensorRT engine of the fusion model on real validation frames (Week 9, step 2).

trtexec only times the engine on random inputs. This script checks what matters for deployment:
1. Accuracy: TensorRT output vs the frozen PyTorch model (FP32, CPU, training forward) on --frames real
   validation keyframes: max abs difference of heatmap/regression and whether decoded detections agree.
2. Latency with real inputs: TensorRT engine (GPU compute only, inputs already on the GPU) vs PyTorch eager
   FP32 on the same GPU, median and p99 over all frames after a warm-up.
3. GPU memory: engine weights + activation memory vs PyTorch peak allocation.
Writes docs/06_model/trt_<version>_<tag>.json.

Example (inside the dev container, with --gpus all):
    python tools/export/verify_trt.py --engine checkpoints/engines/rcf_fusion_v0.2_fp32.plan --tag fp32
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "perception"))

import tensorrt as trt  # noqa: E402
import torch  # noqa: E402

from rcf.data.front_zone import CLASS_GROUPS  # noqa: E402
from rcf.data.sample_cache import iter_shard, list_shards  # noqa: E402
from rcf.export.deploy_model import MAX_POINTS, pad_points  # noqa: E402
from rcf.models.centerpoint_head import decode  # noqa: E402
from rcf.models.fusion import FusionBEV  # noqa: E402
from rcf.train.cache_dataset import collate, record_to_sample  # noqa: E402

INPUTS = ["image", "K", "ego_from_cam", "points", "point_mask"]
TRT_TO_TORCH = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16,
                trt.DataType.INT32: torch.int32, trt.DataType.INT64: torch.int64, trt.DataType.BOOL: torch.bool}


class TrtRunner:
    """Minimal TensorRT runner: static shapes, torch CUDA tensors as I/O buffers, one CUDA stream."""

    def __init__(self, path: Path):
        self.logger = trt.Logger(trt.Logger.WARNING)
        # ScatterElements with a reduction is a TensorRT plugin (libnvinfer_plugin): register plugins first
        if not trt.init_libnvinfer_plugins(self.logger, ""):
            raise RuntimeError("could not register the TensorRT plugins (libnvinfer_plugin)")
        self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"could not load engine {path}")
        self.ctx = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.bufs = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = TRT_TO_TORCH[self.engine.get_tensor_dtype(name)]
            self.bufs[name] = torch.empty(shape, dtype=dtype, device="cuda")
            self.ctx.set_tensor_address(name, self.bufs[name].data_ptr())

    def set_inputs(self, inputs: dict) -> None:
        for name, t in inputs.items():
            self.bufs[name].copy_(t.to(self.bufs[name].dtype))

    def run(self) -> None:
        if not self.ctx.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        self.stream.synchronize()

    def device_memory_bytes(self) -> int:
        for attr in ("device_memory_size_v2", "device_memory_size"):
            if hasattr(self.engine, attr):
                return int(getattr(self.engine, attr))
        return -1


def deploy_inputs(batch, max_points):
    pts, mask = pad_points(batch["points"].float(), batch["point_mask"], max_points)
    return dict(zip(INPUTS, (batch["image"].float(), batch["cam_intrinsic"].float(),
                             batch["ego_from_cam"].float(), pts, mask)))


def dets(hm, reg, grid, score):
    d = np.asarray(decode(hm, reg, grid)[0])
    return d[d[:, 9] >= score] if len(d) else d


def agree(a, b, tol):
    return len(a) == len(b) and (len(a) == 0 or np.abs(a[:, :2] - b[:, :2]).max() < tol)


def pct(x, q):
    return float(np.percentile(np.asarray(x), q))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--engine", required=True)
    ap.add_argument("--tag", required=True, help="precision tag for the report, e.g. fp32 or fp16")
    ap.add_argument("--checkpoint", default="checkpoints/frozen/rcf_fusion_v0.2.pt")
    ap.add_argument("--version", default="v0.2")
    ap.add_argument("--cache", default="/datasets/cache/nuscenes_front_trainval_v1")
    ap.add_argument("--frames", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--score", type=float, default=0.3)
    args = ap.parse_args()
    repo = Path(__file__).resolve().parents[2]

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    gate = bool(ckpt.get("args", {}).get("gate", False))
    model = FusionBEV(num_classes=len(CLASS_GROUPS), pretrained=False, gate=gate)
    model.load_state_dict(ckpt["model"])
    model.eval()

    samples = []
    for shard in list_shards(Path(args.cache)):
        for rec in iter_shard(shard, split="val"):
            samples.append(record_to_sample(rec, model.grid, use_image=True))
            if len(samples) >= args.frames:
                break
        if len(samples) >= args.frames:
            break

    runner = TrtRunner(Path(args.engine))
    max_hm = max_reg = 0.0
    strict = loose = 0
    refs = []
    for s in samples:                                  # 1. accuracy vs the frozen model (CPU, FP32)
        batch = collate([s])
        with torch.no_grad():
            hm_ref, reg_ref, _ = model(batch["image"], batch["cam_intrinsic"], batch["ego_from_cam"],
                                       batch["points"], batch["point_mask"])
        inp = deploy_inputs(batch, MAX_POINTS)
        refs.append((batch, inp))
        runner.set_inputs(inp)
        runner.run()
        hm = runner.bufs["heatmap"].float().cpu()
        reg = runner.bufs["regression"].float().cpu()
        max_hm = max(max_hm, float((hm - hm_ref).abs().max()))
        max_reg = max(max_reg, float((reg - reg_ref).abs().max()))
        a, b = dets(hm_ref, reg_ref, model.grid, args.score), dets(hm, reg, model.grid, args.score)
        strict += int(agree(a, b, 1e-3))
        loose += int(agree(a, b, 0.05))

    # 2. latency with real inputs (already on the GPU; GPU compute only, like trtexec)
    trt_ms = []
    for i in range(args.warmup + len(refs)):
        runner.set_inputs(refs[i % len(refs)][1])
        torch.cuda.synchronize()
        t = time.perf_counter()
        runner.run()
        if i >= args.warmup:
            trt_ms.append((time.perf_counter() - t) * 1e3)
    trt_mem = runner.device_memory_bytes()
    del runner
    torch.cuda.empty_cache()

    model = model.cuda()
    torch.cuda.reset_peak_memory_stats()
    pt_ms = []
    with torch.no_grad():
        for i in range(args.warmup + len(refs)):
            b = refs[i % len(refs)][0]
            x = [b[k].cuda() for k in ("image", "cam_intrinsic", "ego_from_cam", "points", "point_mask")]
            torch.cuda.synchronize()
            t = time.perf_counter()
            model(*x)
            torch.cuda.synchronize()
            if i >= args.warmup:
                pt_ms.append((time.perf_counter() - t) * 1e3)
    pt_peak = torch.cuda.max_memory_allocated()

    engine_mb = Path(args.engine).stat().st_size / 1e6
    res = {"version": args.version, "tag": args.tag, "engine": args.engine, "engine_file_mb": round(engine_mb, 1),
           "tensorrt": trt.__version__, "gpu": torch.cuda.get_device_name(0), "frames": len(samples),
           "accuracy_vs_frozen_pytorch": {"max_abs_diff_heatmap": max_hm, "max_abs_diff_regression": max_reg,
                                          f"identical_detections_tol_1mm": strict,
                                          f"identical_detections_tol_5cm": loose, "score_threshold": args.score},
           "latency_ms": {"tensorrt_median": pct(trt_ms, 50), "tensorrt_p99": pct(trt_ms, 99),
                          "pytorch_fp32_median": pct(pt_ms, 50), "pytorch_fp32_p99": pct(pt_ms, 99)},
           "gpu_memory_mb": {"tensorrt_activations": round(trt_mem / 1e6, 1),
                             "pytorch_peak_allocated": round(pt_peak / 1e6, 1)}}
    out = repo / "docs" / "06_model" / f"trt_{args.version}_{args.tag}.json"
    out.write_text(json.dumps(res, indent=2, default=lambda o: o.item()))

    L, A, M = res["latency_ms"], res["accuracy_vs_frozen_pytorch"], res["gpu_memory_mb"]
    print(f"TensorRT {trt.__version__} engine ({args.tag}, {engine_mb:.0f} MB) on {res['gpu']}, {len(samples)} real val frames")
    print(f"  accuracy vs frozen PyTorch: max |diff| heatmap {max_hm:.2e}, regression {max_reg:.2e}")
    print(f"  identical detections (score >= {args.score}): {strict}/{len(samples)} within 1 mm, "
          f"{loose}/{len(samples)} within 5 cm")
    print(f"  latency  TensorRT: median {L['tensorrt_median']:.2f} ms, p99 {L['tensorrt_p99']:.2f} ms")
    print(f"           PyTorch FP32 eager: median {L['pytorch_fp32_median']:.2f} ms, p99 {L['pytorch_fp32_p99']:.2f} ms"
          f"  -> speed-up x{L['pytorch_fp32_median'] / L['tensorrt_median']:.1f}")
    print(f"  GPU memory  TensorRT activations {M['tensorrt_activations']:.0f} MB (+ weights in the engine), "
          f"PyTorch peak {M['pytorch_peak_allocated']:.0f} MB")
    print(f"wrote {out.relative_to(repo)}")


if __name__ == "__main__":
    main()
