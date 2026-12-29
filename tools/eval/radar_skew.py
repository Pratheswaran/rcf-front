"""Train/deploy skew of the radar input (Week 9, fusion_trt input contract, REQ_SYS_006).

The model was trained on radar built by the cache builder: the keyframe radar scan of the sample plus the
4 older scans, every point moved to the CAMERA timestamp (ego motion + Doppler), velocity rotated into the
ego frame at camera time, 8 columns x y z rcs vx vy age dyn_prop. A ROS node can differ in several ways;
this measures what each costs, with image, calibration and model unchanged, on the same validation frames:

  cache       radar stored in the training cache                                         = reference
  rebuilt     the cache recipe redone here from the raw sweeps (control: should equal cache)
  causal      newest scan at or before the camera time + 4 older (a node cannot wait for a later scan;
              the dataset keyframe scan can be up to ~70 ms after the image)
  scan_ref    keyframe scans, but moved to the NEWEST SCAN time/frame instead of the camera time
              (today's radar_preproc_node behaviour); ages relative to that scan
  no_dynprop  cache radar with the dyn_prop column set to 0 (today's node publishes no dyn_prop)

Writes docs/04_verification/reports/data/radar_skew.json.

Example (inside the dev container, with --gpus all):
    python tools/eval/radar_skew.py --stride 10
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
from nuscenes.nuscenes import NuScenes  # noqa: E402
from nuscenes.utils.data_classes import RadarPointCloud  # noqa: E402

from rcf.data.front_zone import CLASS_GROUPS  # noqa: E402
from rcf.data.nuscenes_front import RADAR, RADAR_FIELDS, _calibration, _ego_pose, load_front_sample  # noqa: E402
from rcf.data.radar_accum import RadarSweep, accumulate  # noqa: E402
from rcf.data.sample_cache import iter_shard, list_shards  # noqa: E402
from rcf.eval.detection import evaluate  # noqa: E402
from rcf.models.centerpoint_head import decode  # noqa: E402
from rcf.models.fusion import FusionBEV  # noqa: E402
from rcf.train.cache_dataset import collate, record_to_sample  # noqa: E402

F = {n: i for i, n in enumerate(RADAR_FIELDS)}
N_SCANS = 5


def sweeps_from(nusc, sd, n):
    """sd and up to n-1 older scans, newest first (like rcf.data.radar_accum.load_radar_sweeps)."""
    out = []
    while sd is not None and len(out) < n:
        path = Path(nusc.dataroot) / sd["filename"]
        if not path.exists():
            break
        ego_from_radar, _ = _calibration(nusc, sd)
        world_from_ego, _ = _ego_pose(nusc, sd)
        pc = RadarPointCloud.from_file(str(path))
        out.append(RadarSweep(pc.points.T.astype(np.float64), sd["timestamp"], ego_from_radar, world_from_ego))
        sd = nusc.get("sample_data", sd["prev"]) if sd["prev"] else None
    return out


def build_radar(sweeps, world_from_ref, ref_us):
    """The cache builder's radar recipe (rcf.data.nuscenes_cache.build_record) for any reference pose/time."""
    if not sweeps:
        return np.zeros((0, 8), np.float32)
    xyz, age = accumulate(sweeps, world_from_ref, ref_us, mode="ego+velocity")
    ref_from_world = np.linalg.inv(world_from_ref)
    raw = np.vstack([sw.points for sw in sweeps])
    rot = [(ref_from_world @ sw.world_from_ego @ sw.ego_from_radar)[:3, :3] for sw in sweeps]
    v_radar = np.column_stack([raw[:, F["vx_comp"]], raw[:, F["vy_comp"]], np.zeros(len(raw))])
    counts = [len(sw.points) for sw in sweeps]
    v_ego = np.vstack([v @ R.T for v, R in zip(np.split(v_radar, np.cumsum(counts)[:-1]), rot)])
    return np.column_stack([xyz, raw[:, F["rcs"]], v_ego[:, 0], v_ego[:, 1], age, raw[:, F["dyn_prop"]]]).astype(np.float32)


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

    variants = ["cache", "rebuilt", "causal", "scan_ref", "no_dynprop"]
    preds = {v: [] for v in variants}
    gts, labels = [], []
    stats = {"rebuilt_max_abs_diff": 0.0, "rebuilt_count_mismatch": 0, "causal_shifted": 0,
             "keyframe_radar_minus_cam_ms": [], "scan_ref_shift_m": []}
    count = 0
    for shard in list_shards(Path(args.cache)):
        for rec in iter_shard(shard, split="val"):
            count += 1
            if (count - 1) % args.stride:
                continue
            s = record_to_sample(rec, model.grid, use_image=True)
            fs = load_front_sample(nusc, rec.key)
            key_sd = nusc.get("sample_data", nusc.get("sample", rec.key)["data"][RADAR])
            key_sweeps = sweeps_from(nusc, key_sd, N_SCANS)
            radar = {"cache": s["radar"]}
            radar["rebuilt"] = build_radar(key_sweeps, fs.world_from_ego_cam, fs.cam_timestamp_us)
            stats["keyframe_radar_minus_cam_ms"].append((key_sd["timestamp"] - fs.cam_timestamp_us) / 1e3)
            if len(radar["rebuilt"]) == len(s["radar"]):
                if len(s["radar"]):
                    stats["rebuilt_max_abs_diff"] = max(stats["rebuilt_max_abs_diff"],
                                                        float(np.abs(radar["rebuilt"] - s["radar"]).max()))
            else:
                stats["rebuilt_count_mismatch"] += 1
            sd = key_sd                                   # causal: newest scan at or before the camera time
            while sd["timestamp"] > fs.cam_timestamp_us and sd["prev"]:
                sd = nusc.get("sample_data", sd["prev"])
            stats["causal_shifted"] += int(sd["token"] != key_sd["token"])
            radar["causal"] = build_radar(sweeps_from(nusc, sd, N_SCANS), fs.world_from_ego_cam, fs.cam_timestamp_us)
            if key_sweeps:                                # reference = newest scan, its ego frame
                radar["scan_ref"] = build_radar(key_sweeps, key_sweeps[0].world_from_ego, key_sweeps[0].timestamp_us)
                if len(radar["scan_ref"]) == len(radar["rebuilt"]) and len(radar["rebuilt"]):
                    stats["scan_ref_shift_m"].append(float(np.median(np.linalg.norm(
                        radar["scan_ref"][:, :2] - radar["rebuilt"][:, :2], axis=1))))
            else:
                radar["scan_ref"] = radar["rebuilt"]
            nd = s["radar"].copy()
            nd[:, 7] = 0.0
            radar["no_dynprop"] = nd

            gts.append(s["gt_boxes"])
            labels.append(s["gt_labels"])
            for v in variants:
                b = collate([{**s, "radar": radar[v]}])
                with torch.no_grad():
                    x = [b[k].cuda() for k in ("image", "cam_intrinsic", "ego_from_cam", "points", "point_mask")]
                    hm, reg, _ = model(*x)
                preds[v].append(np.asarray(decode(hm.float().cpu(), reg.float().cpu(), model.grid)[0], np.float32))
            if len(gts) % 100 == 0:
                print(f"  {len(gts)} frames ({time.time() - t0:.0f} s)", flush=True)

    lag = np.asarray(stats.pop("keyframe_radar_minus_cam_ms"))
    shift = np.asarray(stats.pop("scan_ref_shift_m"))
    res = {"frames": len(gts), "stride": args.stride, "control": stats,
           "keyframe_radar_minus_camera_ms": {"median": float(np.median(lag)), "p5": float(np.percentile(lag, 5)),
                                              "p95": float(np.percentile(lag, 95)), "after_camera_share": float((lag > 0).mean())},
           "scan_ref_median_point_shift_m": {"median": float(np.median(shift)) if len(shift) else None,
                                             "p95": float(np.percentile(shift, 95)) if len(shift) else None},
           "variants": {}}
    print(f"\nradar input skew on {len(gts)} validation keyframes (every {args.stride}th):")
    print(f"  control: rebuilt vs cache max |diff| {stats['rebuilt_max_abs_diff']:.2e}, "
          f"{stats['rebuilt_count_mismatch']} frames with a different point count")
    print(f"  keyframe radar - camera time: median {res['keyframe_radar_minus_camera_ms']['median']:+.0f} ms, "
          f"p5 {res['keyframe_radar_minus_camera_ms']['p5']:+.0f}, p95 {res['keyframe_radar_minus_camera_ms']['p95']:+.0f} ms; "
          f"after the image in {100 * res['keyframe_radar_minus_camera_ms']['after_camera_share']:.0f}% of frames "
          f"(causal selection changes the scan in {stats['causal_shifted']} frames)")
    if len(shift):
        print(f"  scan_ref: median point shift per frame {np.median(shift):.3f} m (p95 {np.percentile(shift, 95):.3f} m)")
    ref = None
    for v in variants:
        r = evaluate(preds[v], gts, labels)
        ref = r["mAP"] if ref is None else ref
        res["variants"][v] = {"mAP": r["mAP"], "delta_points": 100 * (r["mAP"] - ref),
                              "vru_recall_at_0.1fp": r["vru_recall_at_0.1fp"],
                              "per_class_map": {c: x["map"] for c, x in r["per_class"].items()},
                              "car_ave_mps": r["per_class"]["car"].get("ave_mps")}
        per = " ".join(f"{c[:4]} {x['map']:.3f}" for c, x in r["per_class"].items())
        print(f"  {v:<11} mAP {r['mAP']:.4f} ({100 * (r['mAP'] - ref):+.2f} pt)  VRU {r['vru_recall_at_0.1fp']:.3f}  "
              f"car AVE {r['per_class']['car'].get('ave_mps', float('nan')):.2f}   {per}")
    out = repo / "docs/04_verification/reports/data/radar_skew.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"wrote {out.relative_to(repo)}")


if __name__ == "__main__":
    main()
