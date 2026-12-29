"""Train/deploy preprocessing skew of the camera image (Week 9, fusion_trt input contract).

Training images went through: original 1600x900 JPEG -> PIL bilinear 800x450 -> JPEG q90 (cache) ->
decode -> PIL bilinear 800x448. A deployed node receives the original JPEG (/camera/front/image/compressed)
and resizes once. This measures what that difference costs, with everything else (radar, calibration,
model) unchanged, on the same validation keyframes:

  train        the training pipeline (cache record)                                     = reference
  replicate    original JPEG -> the training steps redone here (control: should equal train;
               proves the other rows measure the pipeline, not different source images or intrinsics)
  direct_aa    original JPEG -> one antialiased bilinear resize to 800x448 (PIL BILINEAR,  ~ cv::INTER_AREA)
  direct_noaa  original JPEG -> one plain bilinear resize, no antialiasing (~ cv::INTER_LINEAR, naive GPU kernel)

Intrinsics are rescaled from the original calibration for the direct variants.
Writes docs/04_verification/reports/data/preproc_skew.json.

Example (inside the dev container, with --gpus all):
    python tools/eval/preproc_skew.py --stride 10
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "perception"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from nuscenes.nuscenes import NuScenes  # noqa: E402
from PIL import Image  # noqa: E402

from rcf.data.front_zone import CLASS_GROUPS  # noqa: E402
from rcf.data.sample_cache import iter_shard, list_shards  # noqa: E402
from rcf.eval.detection import evaluate  # noqa: E402
from rcf.models.camera_lss import IMAGE_SIZE  # noqa: E402
from rcf.models.centerpoint_head import decode  # noqa: E402
from rcf.models.fusion import FusionBEV  # noqa: E402
from rcf.train.cache_dataset import collate, record_to_sample  # noqa: E402

H, W = IMAGE_SIZE


def direct_images(nusc, token):
    sd = nusc.get("sample_data", nusc.get("sample", token)["data"]["CAM_FRONT"])
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    img = Image.open(Path(nusc.dataroot) / sd["filename"]).convert("RGB")
    K = np.array(cs["camera_intrinsic"], np.float32)
    K[0] *= W / img.width
    K[1] *= H / img.height
    aa = np.asarray(img.resize((W, H), Image.BILINEAR)).transpose(2, 0, 1)
    buf = io.BytesIO()                                   # control: redo the cache + training steps
    img.resize((round(img.width * 0.5), round(img.height * 0.5)), Image.BILINEAR).save(buf, format="JPEG", quality=90)
    rep = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB").resize((W, H), Image.BILINEAR))
    rep = rep.transpose(2, 0, 1)
    t = torch.from_numpy(np.asarray(img).transpose(2, 0, 1).copy()).float()[None]
    noaa = F.interpolate(t, size=(H, W), mode="bilinear", align_corners=False, antialias=False)
    noaa = noaa.round().clamp(0, 255)[0].to(torch.uint8).numpy()
    return {"replicate": (rep, K), "direct_aa": (aa, K), "direct_noaa": (noaa, K)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", default="checkpoints/frozen/rcf_fusion_v0.2.pt")
    ap.add_argument("--cache", default="/datasets/cache/nuscenes_front_trainval_v1")
    ap.add_argument("--dataroot", default="/datasets/nuscenes")
    ap.add_argument("--stride", type=int, default=10)
    args = ap.parse_args()
    repo = Path(__file__).resolve().parents[2]

    t0 = time.time()
    nusc = NuScenes("v1.0-trainval", args.dataroot, verbose=False)
    print(f"nuScenes metadata loaded in {time.time() - t0:.0f} s")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = FusionBEV(num_classes=len(CLASS_GROUPS), pretrained=False,
                      gate=bool(ckpt.get("args", {}).get("gate", False)))
    model.load_state_dict(ckpt["model"])
    model = model.cuda().eval()

    variants = ["train", "replicate", "direct_aa", "direct_noaa"]
    preds = {v: [] for v in variants}
    gts, labels, pix_diff = [], [], {"replicate": [], "direct_aa": [], "direct_noaa": []}
    count = 0
    for shard in list_shards(Path(args.cache)):
        for rec in iter_shard(shard, split="val"):
            count += 1
            if (count - 1) % args.stride:
                continue
            s = record_to_sample(rec, model.grid, use_image=True)
            gts.append(s["gt_boxes"])
            labels.append(s["gt_labels"])
            alts = direct_images(nusc, rec.key)
            for v in variants:
                if v == "train":
                    img, K = s["image"], s["cam_intrinsic"]
                else:
                    img, K = alts[v]
                    pix_diff[v].append(float(np.abs(img.astype(np.float32) - s["image"].astype(np.float32)).mean()))
                b = collate([{**s, "image": img, "cam_intrinsic": K}])
                with torch.no_grad():
                    x = [b[k].cuda() for k in ("image", "cam_intrinsic", "ego_from_cam", "points", "point_mask")]
                    hm, reg, _ = model(*x)
                preds[v].append(np.asarray(decode(hm.float().cpu(), reg.float().cpu(), model.grid)[0], np.float32))
            if len(gts) % 100 == 0:
                print(f"  {len(gts)} frames ({time.time() - t0:.0f} s)", flush=True)

    res = {"frames": len(gts), "stride": args.stride, "variants": {}}
    print(f"\ncamera preprocessing skew on {len(gts)} validation keyframes (every {args.stride}th):")
    ref = None
    for v in variants:
        r = evaluate(preds[v], gts, labels)
        ref = r["mAP"] if ref is None else ref
        d = float(np.mean(pix_diff[v])) if v in pix_diff else 0.0
        res["variants"][v] = {"mAP": r["mAP"], "delta_points": 100 * (r["mAP"] - ref),
                              "vru_recall_at_0.1fp": r["vru_recall_at_0.1fp"], "mean_abs_pixel_diff": d,
                              "per_class_map": {c: x["map"] for c, x in r["per_class"].items()}}
        per = " ".join(f"{c[:4]} {x['map']:.3f}" for c, x in r["per_class"].items())
        print(f"  {v:<12} mAP {r['mAP']:.4f} ({100 * (r['mAP'] - ref):+.2f} pt)  VRU {r['vru_recall_at_0.1fp']:.3f}  "
              f"pixel diff {d:5.2f}   {per}")
    out = repo / "docs/04_verification/reports/data/preproc_skew.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"wrote {out.relative_to(repo)}")


if __name__ == "__main__":
    main()
