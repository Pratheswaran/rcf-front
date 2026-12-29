"""Accuracy acceptance of TensorRT engines: mAP vs the frozen PyTorch model (Week 9, REQ_SYS_003).

Raw output differences are a debugging tool; reduced precision changes outputs by design. The acceptance
test is detection quality: REQ_SYS_003 allows at most 1.0 mAP point loss versus the FP32 model.
Runs the frozen model (PyTorch FP32 on the GPU) and every --engine on the same validation keyframes
(every --stride-th; 10 -> ~602 frames, the robustness-matrix selection rule; 1 -> full val) and
evaluates all of them with rcf.eval.detection.evaluate (same matching as every earlier report).
Writes docs/06_model/trt_<version>_map.json.

Example (inside the dev container, with --gpus all):
    python tools/export/eval_trt_map.py --engine fp32=checkpoints/engines/rcf_fusion_v0.2_fp32.plan \
        --engine fp16conv=checkpoints/engines/rcf_fusion_v0.2_fp16conv.plan
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "perception"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from rcf.data.front_zone import CLASS_GROUPS  # noqa: E402
from rcf.data.sample_cache import iter_shard, list_shards  # noqa: E402
from rcf.eval.detection import evaluate  # noqa: E402
from rcf.export.deploy_model import MAX_POINTS  # noqa: E402
from rcf.models.centerpoint_head import decode  # noqa: E402
from rcf.models.fusion import FusionBEV  # noqa: E402
from rcf.train.cache_dataset import collate, record_to_sample  # noqa: E402
from verify_trt import TrtRunner, deploy_inputs  # noqa: E402

MAX_LOSS_POINTS = 1.0  # REQ_SYS_003


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--engine", action="append", required=True, help="tag=path, repeatable")
    ap.add_argument("--checkpoint", default="checkpoints/frozen/rcf_fusion_v0.2.pt")
    ap.add_argument("--version", default="v0.2")
    ap.add_argument("--cache", default="/datasets/cache/nuscenes_front_trainval_v1")
    ap.add_argument("--stride", type=int, default=10)
    args = ap.parse_args()
    repo = Path(__file__).resolve().parents[2]
    engines = dict(e.split("=", 1) for e in args.engine)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = FusionBEV(num_classes=len(CLASS_GROUPS), pretrained=False,
                      gate=bool(ckpt.get("args", {}).get("gate", False)))
    model.load_state_dict(ckpt["model"])
    model = model.cuda().eval()
    runners = {tag: TrtRunner(Path(p)) for tag, p in engines.items()}

    preds = {"pytorch_fp32": [], **{t: [] for t in runners}}
    gts, labels = [], []
    count = 0
    t0 = time.time()
    for shard in list_shards(Path(args.cache)):
        for rec in iter_shard(shard, split="val"):
            count += 1
            if (count - 1) % args.stride:
                continue
            s = record_to_sample(rec, model.grid, use_image=True)
            batch = collate([s])
            gts.append(s["gt_boxes"])
            labels.append(s["gt_labels"])
            with torch.no_grad():
                x = [batch[k].cuda() for k in ("image", "cam_intrinsic", "ego_from_cam", "points", "point_mask")]
                hm, reg, _ = model(*x)
            preds["pytorch_fp32"].append(np.asarray(decode(hm.float().cpu(), reg.float().cpu(), model.grid)[0], np.float32))
            inp = deploy_inputs(batch, MAX_POINTS)
            for tag, r in runners.items():
                r.set_inputs(inp)
                r.run()
                d = decode(r.bufs["heatmap"].float().cpu(), r.bufs["regression"].float().cpu(), model.grid)[0]
                preds[tag].append(np.asarray(d, np.float32))
            if len(gts) % 100 == 0:
                print(f"  {len(gts)} frames ({time.time() - t0:.0f} s)", flush=True)

    res = {"version": args.version, "frames": len(gts), "stride": args.stride,
           "requirement": f"REQ_SYS_003: mAP loss <= {MAX_LOSS_POINTS} point vs FP32", "results": {}}
    ref = None
    print(f"\nmAP on {len(gts)} validation keyframes (every {args.stride}th):")
    for tag, p in preds.items():
        r = evaluate(p, gts, labels)
        if ref is None:
            ref = r["mAP"]
        loss = 100 * (ref - r["mAP"])
        ok = loss <= MAX_LOSS_POINTS
        res["results"][tag] = {"mAP": r["mAP"], "loss_points": loss, "pass": ok,
                               "vru_recall_at_0.1fp": r["vru_recall_at_0.1fp"],
                               "per_class_map": {c: v["map"] for c, v in r["per_class"].items()},
                               "engine": engines.get(tag)}
        per = " ".join(f"{c[:4]} {v['map']:.3f}" for c, v in r["per_class"].items())
        verdict = "reference" if tag == "pytorch_fp32" else ("PASS" if ok else "FAIL")
        print(f"  {tag:<14} mAP {r['mAP']:.4f}  loss {loss:+.2f} pt  [{verdict}]   {per}")
    out = repo / "docs" / "06_model" / f"trt_{args.version}_map.json"
    out.write_text(json.dumps(res, indent=2, default=lambda o: o.item()))
    print(f"wrote {out.relative_to(repo)}")


if __name__ == "__main__":
    main()
