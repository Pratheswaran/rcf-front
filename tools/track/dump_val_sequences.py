"""Build validation sequences for the tracker prototype (Week 10).

For every validation keyframe, grouped by scene and sorted by time: the deployed model's detections
(frozen v0.2, run on the causal-radar cache = what the C++ chain sees), each with the conformal position /
velocity variance of its class and range, the ground-truth boxes with their nuScenes instance IDs (track
identity), the ego pose dead-reckoned from CAN like the C++ chain (and the map pose for reference), and the
newest radar scan's points (for the Doppler update). nuScenes keyframes are 2 Hz.

nuScenes-derived: written under checkpoints/ (not tracked).

Example (inside the dev container, --gpus all):
    python tools/track/dump_val_sequences.py
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "perception"))
sys.path.insert(0, str(ROOT / "tools/eval"))

import torch  # noqa: E402
from nuscenes.can_bus.can_bus_api import NuScenesCanBus  # noqa: E402
from nuscenes.nuscenes import NuScenes  # noqa: E402

from rcf.data.front_zone import CLASS_GROUPS, class_group  # noqa: E402
from rcf.data.nuscenes_front import load_front_sample  # noqa: E402
from rcf.data.sample_cache import iter_shard, list_shards  # noqa: E402
from rcf.ego.can_signals import load_scene_can  # noqa: E402
from rcf.models.centerpoint_head import decode  # noqa: E402
from rcf.models.fusion import FusionBEV  # noqa: E402
from rcf.train.cache_dataset import collate, record_to_sample  # noqa: E402
from rcf.uncertainty import ConformalTable  # noqa: E402
from radar_skew import Odometry  # noqa: E402

BOX_KEEP_RANGE_M, BOX_KEEP_HALF_FOV_DEG = 60.0, 45.0   # rcf.data.nuscenes_cache (label filter)
SIGMA_PER_R90 = 1.0 / np.sqrt(2 * np.log(10))


def instance_ids(nusc, fs):
    """Instance tokens of the cache's boxes, in the cache's order (same filter as build_record)."""
    out = []
    for box in fs.boxes_ego:
        x, y = box.center[:2]
        if class_group(box.name) is None or x <= 0 or np.hypot(x, y) > BOX_KEEP_RANGE_M \
                or abs(np.degrees(np.arctan2(y, x))) > BOX_KEEP_HALF_FOV_DEG:
            continue
        out.append(nusc.get("sample_annotation", box.token)["instance_token"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", default="checkpoints/frozen/rcf_fusion_v0.2.pt")
    ap.add_argument("--cache", default="/datasets/cache/nuscenes_front_trainval_v1_causal")
    ap.add_argument("--dataroot", default="/datasets/nuscenes")
    ap.add_argument("--conformal", default="perception/rcf/uncertainty/conformal_runD.json")
    ap.add_argument("--min-score", type=float, default=0.1)
    ap.add_argument("--out", default="checkpoints/track/val_sequences.pkl")
    args = ap.parse_args()
    t0 = time.time()
    nusc = NuScenes("v1.0-trainval", args.dataroot, verbose=False)
    can = NuScenesCanBus(dataroot=args.dataroot)
    table = ConformalTable.load(args.conformal)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = FusionBEV(num_classes=len(CLASS_GROUPS), pretrained=False, gate=bool(ckpt.get("args", {}).get("gate", False)))
    model.load_state_dict(ckpt["model"])
    model = model.cuda().eval()
    odo, scenes, mismatched = {}, {}, 0

    for shard in list_shards(Path(args.cache)):
        for rec in iter_shard(shard, split="val"):
            s = record_to_sample(rec, model.grid, use_image=True)
            b = collate([s])
            with torch.no_grad():
                hm, reg, _ = model(*[b[k].cuda() for k in ("image", "cam_intrinsic", "ego_from_cam", "points", "point_mask")])
            d = np.asarray(decode(hm.float().cpu(), reg.float().cpu(), model.grid)[0], np.float32)
            d = d[d[:, 9] >= args.min_score] if len(d) else np.zeros((0, 11), np.float32)
            rng = np.hypot(d[:, 0], d[:, 1])
            pv = np.array([(table.position_radius(CLASS_GROUPS[int(c)], r) * SIGMA_PER_R90) ** 2 for c, r in zip(d[:, 10], rng)])
            vv = np.array([(table.velocity_radius(CLASS_GROUPS[int(c)], r) * SIGMA_PER_R90) ** 2 for c, r in zip(d[:, 10], rng)])

            fs = load_front_sample(nusc, rec.key)
            scene = fs.scene_name
            if scene not in odo:
                try:
                    odo[scene] = Odometry(load_scene_can(can, scene))
                except Exception:
                    odo[scene] = None
            inst = instance_ids(nusc, fs)
            boxes = rec.arrays["boxes"].astype(np.float32)
            if len(inst) != len(boxes):
                mismatched += 1
                inst = [None] * len(boxes)
            valid = (rec.arrays["box_lidar_pts"] + rec.arrays["box_radar_pts"]) > 0
            radar = rec.arrays["radar"]
            newest = radar[np.isclose(radar[:, 6], radar[:, 6].min())] if len(radar) else radar
            scenes.setdefault(scene, []).append({
                "token": rec.key, "t_us": int(fs.cam_timestamp_us), "dets": d, "pos_var": pv, "vel_var": vv,
                "gt_boxes": boxes, "gt_labels": rec.arrays["labels"].astype(np.int64), "gt_valid": valid,
                "gt_instance": inst,
                "pose_odom": odo[scene].pose(int(fs.cam_timestamp_us)) if odo[scene] is not None else None,
                "pose_map": fs.world_from_ego_cam, "radar_newest": newest.astype(np.float32)})
            n = sum(len(v) for v in scenes.values())
            if n % 1000 == 0:
                print(f"  {n} frames ({time.time() - t0:.0f} s)", flush=True)
    for v in scenes.values():
        v.sort(key=lambda f: f["t_us"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump({"scenes": scenes, "conformal": args.conformal, "checkpoint": args.checkpoint,
                     "cache": args.cache, "min_score": args.min_score}, f)
    n = sum(len(v) for v in scenes.values())
    no_odo = sum(1 for k, v in odo.items() if v is None)
    print(f"wrote {out}: {len(scenes)} scenes, {n} frames ({time.time() - t0:.0f} s); "
          f"instance-ID mismatches {mismatched}; scenes without CAN odometry {no_odo}")


if __name__ == "__main__":
    main()
