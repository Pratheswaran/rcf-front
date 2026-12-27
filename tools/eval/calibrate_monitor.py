"""Calibrate the camera health monitor on clean validation frames and measure how well it detects each
triggering condition (monitor KPIs: false alarms on clean data, detection rate, AUROC).

1. Computes the monitor's camera signals (rcf.monitor.camera_health) on every --stride-th clean validation
   keyframe, day and night.
2. Sets each "degraded" threshold at the --quantile of clean frames (default 99.5 %), so each check alone
   trips on at most 0.5 % of clean frames and all four together on about 2 % or less.
3. Applies every partial camera corruption at severities 1, 3, 5 and reports, per condition, the detection
   rate with the calibrated thresholds and the AUROC of a combined degradation score
   (max over checks of signal / threshold; > 1 means flagged).
4. Writes outputs/monitor/calibration.{json,png} and perception/rcf/monitor/thresholds.json, which
   rcf.monitor loads automatically.

Example (inside the dev container, CPU only, a few minutes):
    python tools/eval/calibrate_monitor.py
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "perception"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from torch.utils.data import DataLoader, IterableDataset, get_worker_info  # noqa: E402

from rcf.corruptions import CORRUPTIONS, apply  # noqa: E402
from rcf.data.sample_cache import iter_shard, list_shards  # noqa: E402
from rcf.models.bev import BevGrid  # noqa: E402
from rcf.monitor import THRESHOLDS_FILE, Thresholds, camera_health  # noqa: E402
from rcf.train.cache_dataset import record_to_sample  # noqa: E402

# signal -> (Thresholds field, direction): "high" = larger is worse, "low" = smaller is worse
CHECKS = {"featureless_frac": ("cam_featureless_frac", "high"), "dark_frac": ("cam_dark_frac", "high"),
          "saturated_frac": ("cam_saturated_frac", "high"), "sharpness": ("cam_sharpness", "low")}
SEVERITIES = (1, 3, 5)


def _identity(x):
    return x


class Frames(IterableDataset):
    def __init__(self, cache, stride, conditions):
        self.shards, self.stride, self.conditions, self.grid = list_shards(Path(cache)), stride, conditions, BevGrid()

    def __iter__(self):
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        count = -1
        for shard in self.shards:
            for rec in iter_shard(shard, split="val"):
                count += 1
                if count % self.stride or (count // self.stride) % nw != wid:
                    continue
                fid = count // self.stride
                s = record_to_sample(rec, self.grid, use_image=True)
                out = {("clean", 0): camera_health(s["image"])}
                for ci, name in enumerate(self.conditions):
                    for sev in SEVERITIES:
                        c = apply(s, name, sev, np.random.default_rng(fid * 100 + ci * 10 + sev))
                        out[(name, sev)] = camera_health(c["image"])
                yield rec.meta["scene"], out


def score(h, thr: Thresholds):
    """Combined degradation score: max over checks of (signal / threshold), oriented so > 1 = flagged."""
    parts = []
    for sig, (field, d) in CHECKS.items():
        t = getattr(thr, field)
        parts.append(h[sig] / max(t, 1e-9) if d == "high" else t / max(h[sig], 1e-9))
    return max(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", default="/datasets/cache/nuscenes_front_trainval_v1")
    ap.add_argument("--dataroot", default="/datasets/nuscenes")
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--quantile", type=float, default=0.995)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="outputs/monitor")
    ap.add_argument("--no-write", action="store_true", help="do not update perception/rcf/monitor/thresholds.json")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    conditions = [n for n, c in CORRUPTIONS.items() if c.sensor == "camera" and not c.binary
                  and n not in ("cam_extrinsic", "cam_extrinsic_yaw")]   # calibration errors leave the image intact
    desc_file = Path(args.dataroot) / args.version / "scene.json"
    night = {s["name"]: "night" in s["description"].lower()
             for s in json.loads(desc_file.read_text())} if desc_file.exists() else {}

    data = {}
    scenes = []
    for scene, hs in DataLoader(Frames(args.cache, args.stride, conditions), batch_size=None,
                                collate_fn=_identity, num_workers=args.workers):
        scenes.append(scene)
        for k, h in hs.items():
            data.setdefault(k, []).append(h)
        if len(scenes) % 200 == 0:
            print(f"  {len(scenes)} frames")
    is_night = np.array([night.get(s, False) for s in scenes])
    clean = data[("clean", 0)]
    print(f"{len(scenes)} clean validation frames ({is_night.sum()} night), {len(conditions)} camera conditions "
          f"x severities {SEVERITIES}")

    # calibrate each threshold on clean frames
    defaults = Thresholds()
    cal = {}
    for sig, (field, d) in CHECKS.items():
        v = np.array([h[sig] for h in clean])
        q = float(np.quantile(v, args.quantile) if d == "high" else np.quantile(v, 1 - args.quantile))
        cal[field] = max(q, 0.01) if d == "high" else q   # floor: a fraction threshold of 0 would be degenerate
        print(f"  {sig:<17} clean median {np.median(v):9.3f}  ->  threshold {cal[field]:9.3f} "
              f"(was {getattr(defaults, field)})")
    thr = Thresholds(**{**asdict(defaults), **cal})

    clean_scores = np.array([score(h, thr) for h in clean])
    fa = float((clean_scores > 1).mean())
    fa_day = float((clean_scores[~is_night] > 1).mean()) if (~is_night).any() else float("nan")
    fa_night = float((clean_scores[is_night] > 1).mean()) if is_night.any() else float("nan")
    old_fa = float((np.array([score(h, defaults) for h in clean]) > 1).mean())
    print(f"\nFalse alarms on clean frames: {fa:.1%} (day {fa_day:.1%}, night {fa_night:.1%}); "
          f"provisional thresholds: {old_fa:.1%}")

    res = {"frames": len(scenes), "night_frames": int(is_night.sum()), "quantile": args.quantile,
           "thresholds": asdict(thr), "false_alarm_clean": fa, "false_alarm_day": fa_day,
           "false_alarm_night": fa_night, "false_alarm_provisional": old_fa, "conditions": {}}
    print(f"\n  {'condition':<16}" + "".join(f"{'det@' + str(s):>9}" for s in SEVERITIES)
          + "".join(f"{'AUROC@' + str(s):>10}" for s in SEVERITIES))
    for name in conditions:
        row, det, auc = {}, [], []
        for sev in SEVERITIES:
            sc = np.array([score(h, thr) for h in data[(name, sev)]])
            d = float((sc > 1).mean())
            a = float(roc_auc_score(np.r_[np.zeros(len(clean_scores)), np.ones(len(sc))],
                                    np.r_[clean_scores, sc]))
            row[str(sev)] = {"detection_rate": d, "auroc": a}
            det.append(d)
            auc.append(a)
        res["conditions"][name] = row
        print(f"  {name:<16}" + "".join(f"{x:>9.2f}" for x in det) + "".join(f"{x:>10.3f}" for x in auc))
    auc3 = {n: r["3"]["auroc"] for n, r in res["conditions"].items()}
    res["kpi_auroc_ge_0.9_at_sev3"] = {n: a >= 0.9 for n, a in auc3.items()}
    print("\nMonitor KPI (AUROC >= 0.9 at severity 3): " +
          ", ".join(f"{n} {'PASS' if a >= 0.9 else 'FAIL'} ({a:.2f})" for n, a in auc3.items()))
    (out / "calibration.json").write_text(json.dumps(res, indent=2))
    if not args.no_write:
        THRESHOLDS_FILE.write_text(json.dumps({"source": "tools/eval/calibrate_monitor.py", "frames": len(scenes),
                                               "quantile": args.quantile, **asdict(thr)}, indent=2))
        print(f"Wrote calibrated thresholds to {THRESHOLDS_FILE}")

    # figure: clean vs severity-3 score distributions
    fig, ax = plt.subplots(figsize=(10, 4.5))
    bins = np.logspace(-2, 2, 60)
    ax.hist(clean_scores, bins=bins, alpha=0.6, density=True, label=f"clean (false alarms {fa:.1%})", color="k")
    for name in conditions:
        sc = np.array([score(h, thr) for h in data[(name, 3)]])
        ax.hist(sc, bins=bins, histtype="step", density=True, lw=1.5,
                label=f"{name} sev 3 (detected {(sc > 1).mean():.0%}, AUROC {auc3[name]:.2f})")
    ax.axvline(1, color="r", ls="--", lw=1)
    ax.set(xscale="log", xlabel="degradation score (max signal / threshold; > 1 = flagged)", ylabel="density",
           title=f"Camera health monitor calibrated on {len(scenes)} clean validation frames")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "calibration.png", dpi=110)
    print(f"Saved {out}/calibration.json and .png")


if __name__ == "__main__":
    main()
