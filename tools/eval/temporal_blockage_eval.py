#!/usr/bin/env python3
"""End-to-end check of the temporal blockage rule (rcf.monitor.TemporalBlockage, ADR-0023) on real drives.

clean      every moving stretch of every drive: false alarms (events, time flagged)
blocked    (unless --clean-only) the TC-CAM-02 blockage, severity 4 (35 %) and 5 (50 %) with sensor noise
           (sigma 2), switched on at the middle of each drive: detected or not, latency from onset
Sources as tools/eval/temporal_blockage_share.py (mini sweeps at 12 Hz, or trainval keyframes at 2 Hz with
--disk-keyframes). Writes the JSON given by --out.
Examples (dev container):
  python tools/eval/temporal_blockage_eval.py
  python tools/eval/temporal_blockage_eval.py --version v1.0-trainval --disk-keyframes --clean-only \\
      --out outputs/eval/temporal_blockage_eval_trainval.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from temporal_blockage_share import blockage, keyframes_from_disk, sweeps_from_metadata  # noqa: E402

from rcf.monitor import TemporalBlockage, Thresholds, load_thresholds  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/datasets/nuscenes")
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--can", default="/datasets/nuscenes/can_bus")
    ap.add_argument("--disk-keyframes", action="store_true")
    ap.add_argument("--clean-only", action="store_true")
    ap.add_argument("--noise", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="outputs/eval/temporal_blockage_eval.json")
    a = ap.parse_args()
    root = Path(a.root)
    thr = load_thresholds()
    source = keyframes_from_disk(root, a.version, a.can) if a.disk_keyframes else sweeps_from_metadata(root, a.version)
    masks = {} if a.clean_only else {sev: blockage(sev, a.seed) for sev in (4, 5)}
    rng = np.random.default_rng(1)
    clean = {"scenes": 0, "moving_s": 0.0, "flagged_s": 0.0, "events": 0, "scenes_with_alarm": []}
    blocked = {sev: {"scenes": 0, "detected": 0, "latency_s": [], "missed": []} for sev in masks}
    for name, frames in source:
        frames = [f for f in frames if f[0].exists()]
        if len(frames) < 4:
            continue
        mid = frames[len(frames) // 2][1]
        tbs = {"clean": TemporalBlockage(thr), **{sev: TemporalBlockage(thr) for sev in masks}}
        prev_t, prev_flag, alarm = None, False, False
        first = {sev: None for sev in masks}
        moving_after = {sev: 0.0 for sev in masks}
        for path, t, speed in frames:
            img = np.asarray(Image.open(path).convert("RGB").resize((800, 448), Image.BILINEAR)).transpose(2, 0, 1)
            dt = 0.0 if prev_t is None else t - prev_t
            prev_t = t
            flag = tbs["clean"].update(t, img, speed)
            if speed > thr.cam_stuck_min_speed:
                clean["moving_s"] += dt
                if flag:
                    clean["flagged_s"] += dt
            if flag and not prev_flag:
                clean["events"] += 1; alarm = True
            prev_flag = flag
            f = img.astype(np.float32)
            for sev, (m, dirt) in masks.items():
                im = img if t < mid else np.clip(f * (1 - m) + dirt + rng.normal(0, a.noise, f.shape) * m,
                                                 0, 255).astype(np.uint8)
                if tbs[sev].update(t, im, speed) and t >= mid and first[sev] is None:
                    first[sev] = t - mid
                if t >= mid and speed > thr.cam_stuck_min_speed:
                    moving_after[sev] += dt
        clean["scenes"] += 1
        if alarm:
            clean["scenes_with_alarm"].append(name)
        for sev in masks:
            if moving_after[sev] < 3.0:        # not enough moving time after onset to judge
                continue
            blocked[sev]["scenes"] += 1
            if first[sev] is not None:
                blocked[sev]["detected"] += 1; blocked[sev]["latency_s"].append(round(first[sev], 2))
            else:
                blocked[sev]["missed"].append(name)
    res = {"source": "disk keyframes" if a.disk_keyframes else "sweeps", "version": a.version,
           "thresholds": {k: getattr(thr, k) for k in Thresholds.__dataclass_fields__ if k.startswith("cam_stuck")
                          or k.startswith("cam_info")}, "clean": clean}
    print(f"clean: {clean['scenes']} drives, {clean['moving_s'] / 60:.1f} min moving; alarms {clean['events']} "
          f"events, flagged {clean['flagged_s']:.1f} s; drives with an alarm: {clean['scenes_with_alarm'][:10]}")
    for sev, b in blocked.items():
        lat = np.array(b["latency_s"]) if b["latency_s"] else np.array([np.nan])
        res[f"sev{sev}"] = {**b, "latency_median_s": round(float(np.median(lat)), 2),
                            "latency_max_s": round(float(np.max(lat)), 2)}
        print(f"blockage sev{sev} ({masks[sev][0].mean():.2f} of the image): detected {b['detected']} of "
              f"{b['scenes']} drives, latency median {np.median(lat):.2f} s, max {np.max(lat):.2f} s; "
              f"missed {b['missed'][:10]}")
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
