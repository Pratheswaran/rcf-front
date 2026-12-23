"""Visual check of one nuScenes front sample: radar on the camera image + bird's-eye view.

Example (inside the dev container):
    python tools/data/inspect_front_sample.py --scene scene-0061 --index 10
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from nuscenes.nuscenes import NuScenes  # noqa: E402

from rcf.data.nuscenes_front import (  # noqa: E402
    iter_scene_samples, load_front_sample, project_radar_to_image, radar_in_ego,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataroot", default="/datasets/nuscenes")
    parser.add_argument("--version", default="v1.0-mini")
    parser.add_argument("--scene", default="scene-0061")
    parser.add_argument("--index", type=int, default=10, help="sample index within the scene")
    parser.add_argument("--out", default="outputs/inspect_front_sample.png")
    args = parser.parse_args()

    nusc = NuScenes(args.version, args.dataroot, verbose=False)
    tokens = list(iter_scene_samples(nusc, args.scene))
    sample = load_front_sample(nusc, tokens[args.index])

    speed = np.hypot(sample.radar_field("vx_comp"), sample.radar_field("vy_comp"))
    uv, depth, keep = project_radar_to_image(sample)
    pts_ego = radar_in_ego(sample)

    fig, (ax_img, ax_bev) = plt.subplots(1, 2, figsize=(18, 6), gridspec_kw={"width_ratios": [1.8, 1]})

    ax_img.imshow(plt.imread(sample.image_path))
    sc = ax_img.scatter(uv[:, 0], uv[:, 1], c=speed[keep], s=40, cmap="plasma", vmin=0, vmax=10,
                        edgecolors="white", linewidths=0.5)
    fig.colorbar(sc, ax=ax_img, fraction=0.025, label="ego-compensated speed [m/s]")
    ax_img.set_title(f"{sample.scene_name} sample {args.index}: {keep.sum()} radar points in view, "
                     f"radar lag {sample.radar_lag_s * 1000:.1f} ms")
    ax_img.axis("off")

    # Bird's-eye view: x forward (up), y left (plotted to the left)
    ax_bev.scatter(-pts_ego[:, 1], pts_ego[:, 0], c=speed, s=15, cmap="plasma", vmin=0, vmax=10)
    for box in sample.boxes_ego:
        corners = box.bottom_corners()[:2]
        ax_bev.fill(-corners[1], corners[0], fill=False, edgecolor="tab:green", linewidth=1)
    for side in (-1, 1):
        angle = np.radians(32) * side
        ax_bev.plot([0, -60 * np.sin(angle)], [0, 60 * np.cos(angle)], "k--", linewidth=0.8)
    ax_bev.plot(0, 0, "r^", markersize=10)
    ax_bev.set_xlim(-40, 40)
    ax_bev.set_ylim(-10, 70)
    ax_bev.set_aspect("equal")
    ax_bev.set_xlabel("lateral [m] (left is left)")
    ax_bev.set_ylabel("forward [m]")
    ax_bev.set_title("Bird's-eye view: radar points + labelled boxes (green), ±32° zone")
    ax_bev.grid(alpha=0.3)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f"Saved {out}  ({len(sample.radar_points)} radar points, {len(sample.boxes_ego)} labelled boxes)")


if __name__ == "__main__":
    main()
