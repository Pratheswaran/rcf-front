"""Build the unified front-sensor training cache from nuScenes (one command, reproducible).

Example (inside the dev container; the cache goes to a writable folder):
    python tools/data/build_cache.py --version v1.0-mini --out /datasets_rw/cache/nuscenes_front_mini_v1
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from nuscenes.nuscenes import NuScenes  # noqa: E402
from nuscenes.utils.splits import create_splits_scenes  # noqa: E402

from rcf.data.front_zone import CLASS_GROUPS  # noqa: E402
from rcf.data.nuscenes_cache import build_record  # noqa: E402
from rcf.data.sample_cache import ShardWriter, iter_cache  # noqa: E402

SPLITS = {"v1.0-mini": ("mini_train", "mini_val"), "v1.0-trainval": ("train", "val")}
COLORS = ("tab:blue", "tab:orange", "tab:red", "tab:purple")


def preview(rec, path: Path) -> None:
    """Image with radar (circles) and lidar depth (dots) + bird's-eye view with boxes and radar."""
    a = rec.arrays
    img = rec.image()
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1.6, 1]})
    ax0.imshow(img)
    uv, d = a["depth_uv"].astype(float), a["depth_m"].astype(float)
    ax0.scatter(uv[:, 0], uv[:, 1], c=d, s=0.3, cmap="viridis_r", vmin=0, vmax=50)
    cam_from_ego = np.linalg.inv(a["ego_from_cam"])
    r = a["radar"]
    pc = (np.c_[r[:, :3], np.ones(len(r))] @ cam_from_ego.T)[:, :3]
    front = pc[:, 2] > 1
    ruv = (pc[front] @ a["cam_intrinsic"].T)[:, :2] / pc[front, 2:3]
    ax0.scatter(ruv[:, 0], ruv[:, 1], s=25, facecolors="none", edgecolors="red", linewidths=1)
    ax0.set_xlim(0, img.shape[1])
    ax0.set_ylim(img.shape[0], 0)
    ax0.set_title(f"{rec.meta['scene']}: lidar depth (dots) + {len(r)} radar points from "
                  f"{rec.meta['radar_scans']} scans (red)")
    ax0.axis("off")
    ax1.scatter(-r[:, 1], r[:, 0], s=4, c="k", label="radar")
    for box, lab in zip(a["boxes"], a["labels"]):
        x, y, _, w, l, _, yaw = box[:7]
        c, s = np.cos(yaw), np.sin(yaw)
        corners = np.array([[l, w], [l, -w], [-l, -w], [-l, w], [l, w]]) / 2 @ np.array([[c, s], [-s, c]])
        ax1.plot(-(corners[:, 1] + y), corners[:, 0] + x, color=COLORS[lab], lw=1.2)
    for g, col in zip(CLASS_GROUPS, COLORS):
        ax1.plot([], [], color=col, label=g)
    ax1.set_xlim(-30, 30)
    ax1.set_ylim(-5, 60)
    ax1.set_aspect("equal")
    ax1.set_xlabel("left  <-  y [m]  ->  right")
    ax1.set_ylabel("x forward [m]")
    ax1.legend(fontsize=7, loc="upper right")
    ax1.set_title("Bird's-eye view (ego frame at camera time)")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataroot", default="/datasets/nuscenes")
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples-per-shard", type=int, default=500)
    ap.add_argument("--image-scale", type=float, default=0.5)
    ap.add_argument("--radar-scans", type=int, default=5)
    ap.add_argument("--only-available", action="store_true",
                    help="skip samples whose files are not on disk (build one downloaded part at a time)")
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)  # always rebuild from scratch: the cache is derived data
    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    split_of = {scene: name for name in SPLITS[args.version] for scene in create_splits_scenes()[name]}

    start = time.monotonic()
    config = {"dataset": "nuscenes", "version": args.version, "image_scale": args.image_scale,
              "radar_scans": args.radar_scans, "radar_compensation": "ego+velocity"}
    root = Path(args.dataroot)
    skipped = 0
    with ShardWriter(out, args.samples_per_shard) as writer:
        for i, sample in enumerate(nusc.sample):
            if args.only_available and not all(
                    (root / nusc.get("sample_data", sample["data"][ch])["filename"]).exists()
                    for ch in ("CAM_FRONT", "RADAR_FRONT", "LIDAR_TOP")):
                skipped += 1  # this sample's files are in a part that is not downloaded (yet)
                continue
            scene = nusc.get("scene", sample["scene_token"])["name"]
            writer.write(build_record(nusc, sample["token"], split_of.get(scene, "unknown"),
                                      args.image_scale, args.radar_scans))
            if (i + 1) % 1000 == 0:
                print(f"  checked {i + 1}/{len(nusc.sample)} samples, cached {len(writer.index)}")
        config["skipped_unavailable_samples"] = skipped
        writer.close(extra_meta={"config": config})
    if not writer.index:
        raise SystemExit("No samples cached: are the front camera, front radar and lidar keyframes extracted?")
    build_s = time.monotonic() - start

    # verify by reading everything back
    start = time.monotonic()
    n, radar_pts, depth_pts, boxes, by_split = 0, [], [], np.zeros(len(CLASS_GROUPS), int), {}
    first = None
    for rec in iter_cache(out):
        first = first or rec
        n += 1
        radar_pts.append(len(rec.arrays["radar"]))
        depth_pts.append(len(rec.arrays["depth_m"]))
        boxes += np.bincount(rec.arrays["labels"], minlength=len(CLASS_GROUPS))
        by_split[rec.meta["split"]] = by_split.get(rec.meta["split"], 0) + 1
    read_s = time.monotonic() - start
    size = sum(f.stat().st_size for f in out.glob("*.tar"))
    preview(first, out / "preview_first_sample.png")

    print(f"\nCache: {out}")
    print(f"  samples {n} ({', '.join(f'{k} {v}' for k, v in by_split.items())}), "
          f"{len(list(out.glob('*.tar')))} shard(s), {size / 1e6:.0f} MB ({size / n / 1e3:.0f} kB per sample)")
    print(f"  build {build_s:.0f} s ({build_s / n * 1e3:.0f} ms/sample), read-back {read_s:.1f} s "
          f"({n / read_s:.0f} samples/s)")
    print(f"  radar points per sample: mean {np.mean(radar_pts):.0f}; lidar depth points: mean {np.mean(depth_pts):.0f}")
    print(f"  boxes: " + ", ".join(f"{g} {c}" for g, c in zip(CLASS_GROUPS, boxes)))
    print(f"  full trainval (34,149 samples) would be about {size / n * 34149 / 1e9:.1f} GB")
    print(f"  preview: {out / 'preview_first_sample.png'}")
    (out / "build_report.json").write_text(json.dumps({
        "samples": n, "splits": by_split, "bytes": size, "build_s": build_s, "read_samples_per_s": n / read_s,
        "radar_points_mean": float(np.mean(radar_pts)), "depth_points_mean": float(np.mean(depth_pts)),
        "boxes": dict(zip(CLASS_GROUPS, map(int, boxes)))}, indent=2))


if __name__ == "__main__":
    main()
