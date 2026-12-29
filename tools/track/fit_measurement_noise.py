"""Fit robust measurement noise of the deployed detector for the tracker (Week 10), on the TRAIN split.

The conformal 90 % radii (Week 7) are coverage guarantees, dominated by rare large errors; used as Kalman
measurement noise they make the filter distrust good detections (validation half A: tracks moved a median
0.21 m / p95 1.35 m away from their own detections and ended up less accurate than them). A Kalman filter
needs the typical spread instead. This runs the frozen model on every --stride-th training keyframe of the
causal-radar cache, matches detections to ground truth (same class, centre distance <= 2 m, Hungarian) and
estimates, per class and range bin (0-15-30-50 m), a robust standard deviation per axis
(1.4826 x median absolute deviation) of the position and velocity errors. Training data only: the tracker
is evaluated on the validation split.

Writes perception/rcf/track/meas_noise_runD.json (derived statistics only).

Example (inside the dev container, --gpus all):
    python tools/track/fit_measurement_noise.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "perception"))

import torch  # noqa: E402

from rcf.data.front_zone import CLASS_GROUPS, in_zone  # noqa: E402
from rcf.data.sample_cache import iter_shard, list_shards  # noqa: E402
from rcf.models.centerpoint_head import decode  # noqa: E402
from rcf.models.fusion import FusionBEV  # noqa: E402
from rcf.train.cache_dataset import collate, record_to_sample  # noqa: E402

RANGE_BINS = [0.0, 15.0, 30.0, 50.0]


def robust_sd(e):
    e = np.asarray(e)
    return float(1.4826 * np.median(np.abs(e - np.median(e)))) if len(e) else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", default="checkpoints/frozen/rcf_fusion_v0.2.pt")
    ap.add_argument("--cache", default="/datasets/cache/nuscenes_front_trainval_v1_causal")
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--score", type=float, default=0.3)
    ap.add_argument("--out", default="perception/rcf/track/meas_noise_runD.json")
    args = ap.parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = FusionBEV(num_classes=len(CLASS_GROUPS), pretrained=False, gate=bool(ckpt.get("args", {}).get("gate", False)))
    model.load_state_dict(ckpt["model"])
    model = model.cuda().eval()
    nb = len(RANGE_BINS) - 1
    err = {(c, b, k): [] for c in range(len(CLASS_GROUPS)) for b in range(nb) for k in ("px", "py", "vx", "vy")}
    count = frames = 0
    for shard in list_shards(Path(args.cache)):
        for rec in iter_shard(shard, split="train"):
            count += 1
            if (count - 1) % args.stride:
                continue
            frames += 1
            s = record_to_sample(rec, model.grid, use_image=True)
            b = collate([s])
            with torch.no_grad():
                hm, reg, _ = model(*[b[k].cuda() for k in ("image", "cam_intrinsic", "ego_from_cam", "points", "point_mask")])
            d = np.asarray(decode(hm.float().cpu(), reg.float().cpu(), model.grid)[0])
            d = d[d[:, 9] >= args.score] if len(d) else np.zeros((0, 11))
            g, lab = s["gt_boxes"], s["gt_labels"]
            ok = in_zone(g[:, 0], g[:, 1]) if len(g) else np.zeros(0, bool)
            for c in range(len(CLASS_GROUPS)):
                dc, gc = d[d[:, 10] == c], g[ok & (lab == c)]
                if not len(dc) or not len(gc):
                    continue
                cost = np.linalg.norm(dc[:, None, :2] - gc[None, :, :2], axis=2)
                for i, j in zip(*linear_sum_assignment(cost)):
                    if cost[i, j] > 2.0:
                        continue
                    rb = min(int(np.searchsorted(RANGE_BINS, np.hypot(*gc[j, :2]), side="right")) - 1, nb - 1)
                    for k, v in zip(("px", "py", "vx", "vy"), (dc[i, 0] - gc[j, 0], dc[i, 1] - gc[j, 1],
                                                               dc[i, 7] - gc[j, 7], dc[i, 8] - gc[j, 8])):
                        err[(c, rb, k)].append(float(v))
            if frames % 500 == 0:
                print(f"  {frames} frames", flush=True)
    table = {"range_bins": RANGE_BINS, "frames": frames, "split": "train", "stride": args.stride,
             "checkpoint": args.checkpoint, "cache": args.cache, "position_sd": {}, "velocity_sd": {}, "matches": {}}
    print(f"robust measurement noise from {frames} training keyframes (sd per axis, m | m/s):")
    for c, name in enumerate(CLASS_GROUPS):
        ps, vs, ns = [], [], []
        for rb in range(nb):
            px, py = robust_sd(err[(c, rb, "px")]), robust_sd(err[(c, rb, "py")])
            vx, vy = robust_sd(err[(c, rb, "vx")]), robust_sd(err[(c, rb, "vy")])
            ps.append(None if px is None else float(np.sqrt(0.5 * (px ** 2 + py ** 2))))
            vs.append(None if vx is None else float(np.sqrt(0.5 * (vx ** 2 + vy ** 2))))
            ns.append(len(err[(c, rb, "px")]))
        table["position_sd"][name], table["velocity_sd"][name], table["matches"][name] = ps, vs, ns
        print(f"  {name:<11} position {['%.2f' % x if x is not None else '-' for x in ps]}  "
              f"velocity {['%.2f' % x if x is not None else '-' for x in vs]}  matches {ns}")
    Path(args.out).write_text(json.dumps(table, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
