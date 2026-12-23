"""Dataset statistics for the front sensors: radar lag, point counts, radar hit rate per class.

Example (inside the dev container):
    python tools/data/front_stats.py --version v1.0-mini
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

from rcf.data.front_zone import (  # noqa: E402
    CLASS_GROUPS, RANGE_BINS_M, class_group, in_zone, points_in_box_bev,
)
from rcf.data.nuscenes_front import load_front_sample, project_radar_to_image, radar_in_ego  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataroot", default="/datasets/nuscenes")
    parser.add_argument("--version", default="v1.0-mini")
    parser.add_argument("--outdir", default="outputs/stats")
    args = parser.parse_args()

    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    lags_ms, pts_total, pts_in_view = [], [], []
    hits = defaultdict(lambda: [0, 0])  # (class, range_bin) -> [objects with >=1 radar hit, objects]

    for i, rec in enumerate(nusc.sample):
        s = load_front_sample(nusc, rec["token"])
        lags_ms.append(s.radar_lag_s * 1000)
        pts_total.append(len(s.radar_points))
        pts_in_view.append(int(project_radar_to_image(s)[2].sum()))
        xy = radar_in_ego(s)[:, :2]
        for box in s.boxes_ego:
            group = class_group(box.name)
            if group is None or not in_zone(np.array([box.center[0]]), np.array([box.center[1]]))[0]:
                continue
            rng = float(np.hypot(*box.center[:2]))
            rbin = min(int(np.searchsorted(RANGE_BINS_M, rng, side="right")) - 1, len(RANGE_BINS_M) - 2)
            hits[(group, rbin)][1] += 1
            hits[(group, rbin)][0] += int(points_in_box_bev(box, xy).any())
        if (i + 1) % 100 == 0:
            print(f"  processed {i + 1}/{len(nusc.sample)} samples")

    lags = np.array(lags_ms)
    summary = {
        "version": args.version,
        "samples": len(lags),
        "radar_lag_ms": {"mean": float(lags.mean()), "abs_p95": float(np.percentile(np.abs(lags), 95)),
                         "abs_max": float(np.abs(lags).max())},
        "radar_points_per_scan": {"mean": float(np.mean(pts_total)), "min": int(np.min(pts_total)),
                                  "max": int(np.max(pts_total))},
        "radar_points_in_camera_view": {"mean": float(np.mean(pts_in_view))},
        "radar_hit_rate_in_zone": {},
    }
    for group in CLASS_GROUPS:
        per_bin = {}
        for b in range(len(RANGE_BINS_M) - 1):
            hit, n = hits[(group, b)]
            per_bin[f"{RANGE_BINS_M[b]}-{RANGE_BINS_M[b + 1]}m"] = {"objects": n, "hit_rate": hit / n if n else None}
        tot_hit = sum(hits[(group, b)][0] for b in range(len(RANGE_BINS_M) - 1))
        tot_n = sum(hits[(group, b)][1] for b in range(len(RANGE_BINS_M) - 1))
        summary["radar_hit_rate_in_zone"][group] = {"objects": tot_n, "hit_rate": tot_hit / tot_n if tot_n else None,
                                                    "by_range": per_bin}

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"front_stats_{args.version}.json").write_text(json.dumps(summary, indent=2))

    print(f"\nSamples: {summary['samples']}")
    print(f"Radar lag vs camera: mean {summary['radar_lag_ms']['mean']:.1f} ms, "
          f"|lag| p95 {summary['radar_lag_ms']['abs_p95']:.1f} ms, max {summary['radar_lag_ms']['abs_max']:.1f} ms")
    print(f"Radar points per scan: mean {summary['radar_points_per_scan']['mean']:.0f} "
          f"(min {summary['radar_points_per_scan']['min']}, max {summary['radar_points_per_scan']['max']}), "
          f"in camera view: mean {summary['radar_points_in_camera_view']['mean']:.0f}")
    print("\nObjects in the perception zone with at least one front-radar hit:")
    print(f"  {'class':<11}{'objects':>8}{'hit rate':>10}   " + " ".join(f"{k:>7}" for k in per_bin))
    for group in CLASS_GROUPS:
        g = summary["radar_hit_rate_in_zone"][group]
        rate = "-" if g["hit_rate"] is None else f"{g['hit_rate']:.0%}"
        by = " ".join("      -" if v["hit_rate"] is None else f"{v['hit_rate']:>7.0%}" for v in g["by_range"].values())
        print(f"  {group:<11}{g['objects']:>8}{rate:>10}   {by}")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    axes[0].hist(lags, bins=30, color="tab:blue")
    axes[0].set(title="Camera minus radar timestamp (negative = radar newer)", xlabel="camera - radar [ms]", ylabel="samples")
    axes[1].hist(pts_total, bins=30, color="tab:orange", alpha=0.7, label="whole scan")
    axes[1].hist(pts_in_view, bins=30, color="tab:green", alpha=0.7, label="inside camera view")
    axes[1].set(title="Radar points per front-radar scan", xlabel="points", ylabel="samples")
    axes[1].legend()
    centers = [(RANGE_BINS_M[b] + RANGE_BINS_M[b + 1]) / 2 for b in range(len(RANGE_BINS_M) - 1)]
    for group in CLASS_GROUPS:
        rates = [v["hit_rate"] for v in summary["radar_hit_rate_in_zone"][group]["by_range"].values()]
        axes[2].plot(centers, [np.nan if r is None else r for r in rates], "o-", label=group)
    axes[2].set(title="Share of objects with >=1 radar hit", xlabel="range [m]", ylabel="hit rate", ylim=(0, 1.05))
    axes[2].legend()
    axes[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / f"front_stats_{args.version}.png", dpi=110)
    print(f"\nSaved {outdir}/front_stats_{args.version}.json and .png")


if __name__ == "__main__":
    main()
