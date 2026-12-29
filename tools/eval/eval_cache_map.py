"""Score several checkpoints on the validation split of several caches (Week 9, causal-radar fine-tuning).

Every (model, cache) pair is evaluated with rcf.eval.detection.evaluate on the same keyframes; the caches
used here share images and ground truth and differ only in the radar input (original keyframe selection vs
causal selection, tools/data/derive_causal_cache.py), so the table separates the effect of the training
data from the effect of the evaluation data.

Example (inside the dev container, --gpus all):
    python tools/eval/eval_cache_map.py \\
        --model D=checkpoints/frozen/rcf_fusion_v0.2.pt --model E=checkpoints/fusion_causal_ft/best.pt \\
        --cache original=/datasets/cache/nuscenes_front_trainval_v1 \\
        --cache causal=/datasets/cache/nuscenes_front_trainval_v1_causal
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "perception"))

import torch  # noqa: E402

from rcf.data.front_zone import CLASS_GROUPS  # noqa: E402
from rcf.data.sample_cache import iter_shard, list_shards  # noqa: E402
from rcf.eval.detection import evaluate  # noqa: E402
from rcf.models.centerpoint_head import decode  # noqa: E402
from rcf.models.fusion import FusionBEV  # noqa: E402
from rcf.train.cache_dataset import collate, record_to_sample  # noqa: E402


def load(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    m = FusionBEV(num_classes=len(CLASS_GROUPS), pretrained=False, gate=bool(ckpt.get("args", {}).get("gate", False)))
    m.load_state_dict(ckpt["model"])
    return m.cuda().eval(), ckpt.get("epoch")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", action="append", required=True, help="name=checkpoint, repeatable")
    ap.add_argument("--cache", action="append", required=True, help="name=cache dir, repeatable")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--out", default="docs/04_verification/reports/data/causal_finetune.json")
    args = ap.parse_args()
    models = {k: load(v) for k, v in (m.split("=", 1) for m in args.model)}
    caches = dict(c.split("=", 1) for c in args.cache)
    grid = next(iter(models.values()))[0].grid
    res = {"stride": args.stride, "models": {k: v for k, v in (m.split("=", 1) for m in args.model)},
           "caches": caches, "results": {}}
    t0 = time.time()
    for cname, cdir in caches.items():
        preds = {m: [] for m in models}
        gts, labels, count = [], [], 0
        for shard in list_shards(Path(cdir)):
            for rec in iter_shard(shard, split="val"):
                count += 1
                if (count - 1) % args.stride:
                    continue
                s = record_to_sample(rec, grid, use_image=True)
                gts.append(s["gt_boxes"])
                labels.append(s["gt_labels"])
                b = collate([s])
                x = [b[k].cuda() for k in ("image", "cam_intrinsic", "ego_from_cam", "points", "point_mask")]
                with torch.no_grad():
                    for mname, (model, _) in models.items():
                        hm, reg, _ = model(*x)
                        preds[mname].append(np.asarray(decode(hm.float().cpu(), reg.float().cpu(), grid)[0], np.float32))
                if len(gts) % 1000 == 0:
                    print(f"  {cname}: {len(gts)} frames ({time.time() - t0:.0f} s)", flush=True)
        for mname in models:
            r = evaluate(preds[mname], gts, labels)
            res["results"][f"{mname}@{cname}"] = {"mAP": r["mAP"], "vru_recall_at_0.1fp": r["vru_recall_at_0.1fp"],
                                                 "per_class_map": {c: v["map"] for c, v in r["per_class"].items()},
                                                 "frames": len(gts)}
    print(f"\nmAP (VRU recall) on the validation split, every {args.stride}th keyframe:")
    print(f"  {'model':<8}" + "".join(f"{c:>22}" for c in caches))
    for mname, (_, ep) in models.items():
        cells = []
        for c in caches:
            r = res["results"][f"{mname}@{c}"]
            cells.append(f"{r['mAP']:.4f} ({r['vru_recall_at_0.1fp']:.3f})")
        print(f"  {mname:<8}" + "".join(f"{x:>22}" for x in cells) + f"   (epoch {ep})")
    for mname in models:
        per = " ".join(f"{c[:4]} {v:.3f}" for c, v in res["results"][f"{mname}@{list(caches)[-1]}"]["per_class_map"].items())
        print(f"  {mname} on {list(caches)[-1]}: {per}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
