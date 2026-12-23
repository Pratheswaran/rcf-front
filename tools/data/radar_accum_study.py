"""Experiment: does stacking several radar scans help, and does motion compensation matter?

Compares accumulation variants on every sample, using the in-zone radar hit rate per class
(same definition as front_stats.py) plus an "on-target" ratio for moving objects:
points inside the box (0.5 m margin) / points near the box (3 m margin). Smearing lowers it.

Example (inside the dev container):
    python tools/data/radar_accum_study.py --version v1.0-mini
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from nuscenes.nuscenes import NuScenes  # noqa: E402

from rcf.data.front_zone import CLASS_GROUPS, class_group, in_zone, points_in_box_bev  # noqa: E402
from rcf.data.nuscenes_front import load_front_sample  # noqa: E402
from rcf.data.radar_accum import accumulate, load_radar_sweeps  # noqa: E402

VARIANTS = [  # (label, number of scans, mode)
    ("1 scan", 1, "ego"),
    ("3 scans", 3, "ego"),
    ("5 scans", 5, "ego"),
    ("5 scans + velocity", 5, "ego+velocity"),
    ("5 scans naive", 5, "none"),
]
MOVING_MPS = 1.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataroot", default="/datasets/nuscenes")
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--outdir", default="outputs/stats")
    args = ap.parse_args()

    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    max_scans = max(n for _, n, _ in VARIANTS)
    hits = defaultdict(lambda: [0, 0])      # (variant, class or "moving"/"static") -> [hit, total]
    on_target = defaultdict(lambda: [0, 0])  # variant -> [points inside, points near], moving objects
    n_points = defaultdict(list)             # variant -> accumulated points in zone per sample

    for i, rec in enumerate(nusc.sample):
        s = load_front_sample(nusc, rec["token"])
        sweeps = load_radar_sweeps(nusc, rec["token"], max_scans)
        objects = []
        for box in s.boxes_ego:
            group = class_group(box.name)
            if group is None or not in_zone(np.array([box.center[0]]), np.array([box.center[1]]))[0]:
                continue
            speed = float(np.linalg.norm(np.nan_to_num(nusc.box_velocity(box.token))[:2]))
            objects.append((box, group, speed >= MOVING_MPS))

        for label, n, mode in VARIANTS:
            xyz, _ = accumulate(sweeps[:n], s.world_from_ego_cam, s.cam_timestamp_us, mode)
            xy = xyz[:, :2]
            n_points[label].append(int(in_zone(xy[:, 0], xy[:, 1]).sum()))
            for box, group, moving in objects:
                inside = points_in_box_bev(box, xy)
                hit = int(inside.any())
                for key in (group, "moving" if moving else "static"):
                    hits[(label, key)][0] += hit
                    hits[(label, key)][1] += 1
                if moving:
                    on_target[label][0] += int(inside.sum())
                    on_target[label][1] += int(points_in_box_bev(box, xy, margin_m=3.0).sum())
        if (i + 1) % 100 == 0:
            print(f"  processed {i + 1}/{len(nusc.sample)} samples")

    def rate(h):
        return h[0] / h[1] if h[1] else None

    summary = {"version": args.version, "samples": len(nusc.sample), "moving_threshold_mps": MOVING_MPS,
               "variants": {}}
    for label, n, mode in VARIANTS:
        summary["variants"][label] = {
            "scans": n, "mode": mode,
            "points_in_zone_mean": float(np.mean(n_points[label])),
            "hit_rate": {k: rate(hits[(label, k)]) for k in (*CLASS_GROUPS, "moving", "static")},
            "objects": {k: hits[(label, k)][1] for k in (*CLASS_GROUPS, "moving", "static")},
            "on_target_ratio_moving": rate(on_target[label]),
        }

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    stem = outdir / f"radar_accum_{args.version}"
    Path(f"{stem}.json").write_text(json.dumps(summary, indent=2))

    cols = (*CLASS_GROUPS, "moving", "static")
    print(f"\nSamples: {summary['samples']}  (moving = box speed >= {MOVING_MPS} m/s)")
    print(f"Objects: " + ", ".join(f"{k} {summary['variants']['1 scan']['objects'][k]}" for k in cols))
    print(f"\n  {'variant':<20}{'pts':>5}" + "".join(f"{k:>11}" for k in cols) + f"{'on-target':>11}")
    for label, v in summary["variants"].items():
        row = "".join(f"{v['hit_rate'][k]:>11.0%}" for k in cols)
        print(f"  {label:<20}{v['points_in_zone_mean']:>5.0f}{row}{v['on_target_ratio_moving']:>11.0%}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    x = np.arange(len(CLASS_GROUPS))
    width = 0.8 / len(VARIANTS)
    for j, (label, v) in enumerate(summary["variants"].items()):
        axes[0].bar(x + j * width, [v["hit_rate"][k] for k in CLASS_GROUPS], width, label=label)
    axes[0].set_xticks(x + width * (len(VARIANTS) - 1) / 2, CLASS_GROUPS)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("share of objects with >=1 radar hit")
    axes[0].set_title("Radar hit rate by class")
    axes[0].legend(fontsize=8)
    labels = list(summary["variants"])
    axes[1].bar(labels, [summary["variants"][k]["on_target_ratio_moving"] for k in labels], color="tab:green")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Moving objects: points on target / points near target")
    axes[1].tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(Path(f"{stem}.png"), dpi=110)
    print(f"\nSaved {stem}.json and .png")


if __name__ == "__main__":
    main()
