"""Export a model to ONNX and verify it on real validation frames (Week 9, step 1; fallback models Step 76).

--model fusion (default, frozen v0.2), radar (radar-only fallback, RadarBaseline) or camera (camera-only
fallback, CameraLSS); the single-sensor models keep their own inputs (radar: points, point_mask; camera:
image, K, ego_from_cam).

1. Loads the frozen checkpoint and wraps it in rcf.export.deploy_model.DeployableFusion (static operations,
   same weights).
2. Exports with the torch.export-based exporter (opset 18), checks the graph, lists its operator types.
3. Verifies on --frames real validation keyframes: ONNX Runtime output vs the original PyTorch model
   (training forward, unpadded points), max abs difference of heatmap and regression, and whether the
   decoded detections are the same; also how often a frame has more radar points than the fixed input.
4. Writes the .onnx next to the frozen weights and a manifest (SHA-256, inputs, results) to docs/06_model/.

Example (inside the dev container):
    python tools/export/export_onnx.py
    python tools/export/export_onnx.py --model radar --checkpoint checkpoints/radar_baseline/best.pt --version radar_v0.2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "perception"))

import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402

from rcf.data.front_zone import CLASS_GROUPS  # noqa: E402
from rcf.data.sample_cache import iter_shard, list_shards  # noqa: E402
from rcf.export.deploy_model import MAX_POINTS, DeployableCamera, DeployableFusion, DeployableRadar, pad_points  # noqa: E402
from rcf.models.camera_lss import CameraLSS  # noqa: E402
from rcf.models.centerpoint_head import decode  # noqa: E402
from rcf.models.fusion import FusionBEV  # noqa: E402
from rcf.models.radar_baseline import RadarBaseline  # noqa: E402
from rcf.train.cache_dataset import collate, record_to_sample  # noqa: E402

ALL_INPUTS = ["image", "K", "ego_from_cam", "points", "point_mask"]
MODEL_INPUTS = {"fusion": ALL_INPUTS, "radar": ["points", "point_mask"], "camera": ["image", "K", "ego_from_cam"]}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def deploy_inputs(batch, max_points):
    pts, mask = pad_points(batch["points"].float(), batch["point_mask"], max_points)
    return (batch["image"].float(), batch["cam_intrinsic"].float(), batch["ego_from_cam"].float(), pts, mask)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", choices=sorted(MODEL_INPUTS), default="fusion")
    ap.add_argument("--checkpoint", default="checkpoints/frozen/rcf_fusion_v0.2.pt")
    ap.add_argument("--version", default="v0.2")
    ap.add_argument("--cache", default="/datasets/cache/nuscenes_front_trainval_v1")
    ap.add_argument("--frames", type=int, default=50)
    ap.add_argument("--max-points", type=int, default=MAX_POINTS)
    ap.add_argument("--score", type=float, default=0.3, help="detection threshold for the agreement check")
    args = ap.parse_args()
    repo = Path(__file__).resolve().parents[2]
    ckpt_path = Path(args.checkpoint)
    out_path = ckpt_path.with_suffix(".onnx")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    n_cls = len(CLASS_GROUPS)
    if args.model == "fusion":
        model = FusionBEV(num_classes=n_cls, pretrained=False, gate=bool(ckpt.get("args", {}).get("gate", False)))
    elif args.model == "radar":
        model = RadarBaseline(num_classes=n_cls)
    else:
        model = CameraLSS(num_classes=n_cls, pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    deploy = {"fusion": DeployableFusion, "radar": DeployableRadar, "camera": DeployableCamera}[args.model](model).eval()
    INPUTS = MODEL_INPUTS[args.model]
    pick = [ALL_INPUTS.index(k) for k in INPUTS]

    def reference(batch):
        if args.model == "fusion":
            return model(batch["image"], batch["cam_intrinsic"], batch["ego_from_cam"], batch["points"],
                         batch["point_mask"])[:2]
        if args.model == "radar":
            return model(batch["points"], batch["point_mask"])[:2]
        return model(batch["image"], batch["cam_intrinsic"], batch["ego_from_cam"])[:2]

    # real validation frames
    samples = []
    for shard in list_shards(Path(args.cache)):
        for rec in iter_shard(shard, split="val"):
            samples.append(record_to_sample(rec, model.grid, use_image=True))
            if len(samples) >= args.frames:
                break
        if len(samples) >= args.frames:
            break
    example = tuple(deploy_inputs(collate(samples[:1]), args.max_points)[i] for i in pick)

    t0 = time.time()
    torch.onnx.export(deploy, example, str(out_path), input_names=INPUTS, output_names=["heatmap", "regression"],
                      opset_version=18, dynamo=True)
    export_s = time.time() - t0
    graph = onnx.load(str(out_path))                      # loads the weights from the .data file too
    onnx.save_model(graph, str(out_path), save_as_external_data=False)   # one self-contained file (< 2 GB)
    data_file = out_path.with_name(out_path.name + ".data")
    if data_file.exists():
        data_file.unlink()
    onnx.checker.check_model(graph)
    ops = sorted({n.op_type for n in graph.graph.node})
    print(f"exported {out_path} ({out_path.stat().st_size / 1e6:.1f} MB, {len(graph.graph.node)} nodes, "
          f"{len(ops)} operator types) in {export_s:.0f} s")

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    max_hm = max_reg = 0.0
    same_dets = truncated = 0
    ort_ms = []
    for s in samples:
        batch = collate([s])
        if int(batch["point_mask"].sum()) > args.max_points:
            truncated += 1
        inp = tuple(deploy_inputs(batch, args.max_points)[i] for i in pick)
        with torch.no_grad():
            hm_ref, reg_ref = reference(batch)
        t = time.perf_counter()
        hm, reg = sess.run(None, {k: v.numpy() for k, v in zip(INPUTS, inp)})
        ort_ms.append((time.perf_counter() - t) * 1e3)
        max_hm = max(max_hm, float(np.abs(hm - hm_ref.numpy()).max()))
        max_reg = max(max_reg, float(np.abs(reg - reg_ref.numpy()).max()))
        d_ref = decode(hm_ref, reg_ref, model.grid)[0]
        d_onnx = decode(torch.from_numpy(hm), torch.from_numpy(reg), model.grid)[0]
        a, b = np.asarray(d_ref), np.asarray(d_onnx)
        a, b = a[a[:, 9] >= args.score], b[b[:, 9] >= args.score]
        if len(a) == len(b) and (len(a) == 0 or np.abs(a[:, :2] - b[:, :2]).max() < 1e-3):
            same_dets += 1

    res = {"version": args.version, "model": args.model, "onnx_file": str(out_path), "sha256": sha256(out_path),
           "source_checkpoint": str(ckpt_path), "source_sha256": sha256(ckpt_path), "opset": 18,
           "exporter": f"torch.onnx dynamo (torch {torch.__version__})", "nodes": len(graph.graph.node),
           "operators": ops,
           "inputs": {k: v for k, v in {"image": [1, 3, 448, 800], "K": [1, 3, 3], "ego_from_cam": [1, 4, 4],
                      "points": [1, args.max_points, 8], "point_mask": [1, args.max_points]}.items() if k in INPUTS},
           "outputs": {"heatmap": [1, len(CLASS_GROUPS), 128, 128], "regression": [1, 10, 128, 128]},
           "verification": {"frames": len(samples), "max_abs_diff_heatmap": max_hm, "max_abs_diff_regression": max_reg,
                            "frames_identical_detections": same_dets, "frames_with_truncated_points": truncated,
                            "onnxruntime_cpu_ms_median": float(np.median(ort_ms))}}
    man = repo / "docs" / "06_model" / f"onnx_{args.version}.json"
    man.write_text(json.dumps(res, indent=2))
    v = res["verification"]
    print(f"\nONNX Runtime (CPU) vs PyTorch on {v['frames']} validation frames:")
    print(f"  max |diff| heatmap {max_hm:.2e}, regression {max_reg:.2e}")
    print(f"  identical detections (score >= {args.score}): {same_dets}/{len(samples)} frames")
    print(f"  frames with more than {args.max_points} radar points (truncated): {truncated}")
    print(f"  ONNX Runtime CPU latency: median {v['onnxruntime_cpu_ms_median']:.0f} ms (reference only; TensorRT next)")
    print(f"  scatter operators for TensorRT: {[o for o in ops if 'Scatter' in o]}")
    print(f"Manifest: {man.relative_to(repo)}")


if __name__ == "__main__":
    main()
