"""Render one validation drive as a demo: camera view with 3D boxes + bird's-eye view with radar and speed arrows.

For every keyframe (2 Hz) of the chosen scene it runs the trained model (batch 1) and draws:
  left   front camera, predicted boxes (class colour, score) and ground truth (thin white)
  right  bird's-eye view: radar points (colour = compensated speed), ground truth, predictions with
         velocity arrows (where the object will be in 1 s) and speed labels, field-of-view lines, range rings
  title  scene, frame, ego speed from CAN, number of detections, measured model latency
Outputs PNG frames, an animated GIF (README / LinkedIn) and an MP4 if ffmpeg is installed.

Examples (inside the dev container):
    python tools/demo/render_drive.py --list                       # rank validation scenes by content
    python tools/demo/render_drive.py --scene scene-0103            # render one drive
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "perception"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from rcf.data.front_zone import CLASS_GROUPS  # noqa: E402
from rcf.data.sample_cache import iter_shard  # noqa: E402
from rcf.models.bev import BevGrid  # noqa: E402
from rcf.models.centerpoint_head import decode  # noqa: E402
from rcf.train.cache_dataset import collate, record_to_sample  # noqa: E402

COLOURS = {"car": "#4da3ff", "truck_bus": "#ffb000", "pedestrian": "#ff4d6d", "cyclist": "#3ddc84"}
HALF_FOV_DEG = 32.0
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


# ----------------------------------------------------------------------------------------------- geometry
def box_corners(b):
    """(8, 3) corners of an ego-frame box [x y z w l h yaw ...]; first 4 = bottom face, 0-1 = front edge."""
    x, y, z, w, l, h, yaw = b[:7]
    dx, dy = np.array([1, 1, -1, -1]) * l / 2, np.array([1, -1, -1, 1]) * w / 2
    c, s = np.cos(yaw), np.sin(yaw)
    px, py = x + c * dx - s * dy, y + s * dx + c * dy
    zb, zt = np.full(4, z - h / 2), np.full(4, z + h / 2)
    return np.vstack([np.column_stack([px, py, zb]), np.column_stack([px, py, zt])])


def project(corners_ego, ego_from_cam, K):
    """Ego-frame points -> pixel coordinates and camera depth."""
    cam_from_ego = np.linalg.inv(ego_from_cam)
    pc = corners_ego @ cam_from_ego[:3, :3].T + cam_from_ego[:3, 3]
    z = pc[:, 2]
    uv = (pc @ K.T)[:, :2] / np.maximum(z, 1e-3)[:, None]
    return uv, z


def draw_box_image(ax, b, ego_from_cam, K, colour, lw, ls="-"):
    uv, z = project(box_corners(b), ego_from_cam, K)
    for i, j in EDGES:
        if z[i] > 0.5 and z[j] > 0.5:
            ax.plot(uv[[i, j], 0], uv[[i, j], 1], color=colour, lw=lw, ls=ls)
    return uv, z


def to_plot(x, y):
    """Ego (x forward, y left) -> plot (right, up)."""
    return -y, x


def draw_box_bev(ax, b, colour, lw, ls="-"):
    c = box_corners(b)[[0, 1, 2, 3, 0]]
    px, py = to_plot(c[:, 0], c[:, 1])
    ax.plot(px, py, color=colour, lw=lw, ls=ls)
    fx, fy = to_plot(c[:2, 0], c[:2, 1])   # front edge marks heading
    ax.plot(fx, fy, color=colour, lw=lw * 2)


# ----------------------------------------------------------------------------------------------- data
def scene_records(cache: Path, scene: str):
    index = json.loads((cache / "index.json").read_text())
    entries = [s for s in index["samples"] if s["scene"] == scene]
    if not entries:
        raise SystemExit(f"{scene} is not in {cache}")
    wanted = {s["key"] for s in entries}
    recs = [r for shard in sorted({s["shard"] for s in entries}) for r in iter_shard(cache / shard, wanted=wanted)]
    return sorted(recs, key=lambda r: r.meta["cam_timestamp_us"]), entries[0]["split"]


def scene_descriptions(dataroot: Path, version: str):
    f = dataroot / version / "scene.json"
    return {s["name"]: s["description"] for s in json.loads(f.read_text())} if f.exists() else {}


def list_scenes(cache: Path, dataroot: Path, version: str, top: int):
    desc = scene_descriptions(dataroot, version)
    index = json.loads((cache / "index.json").read_text())
    counts = {}
    for shard in sorted({s["shard"] for s in index["samples"] if s["split"] == "val"}):
        for rec in iter_shard(cache / shard, split="val"):
            c = counts.setdefault(rec.meta["scene"], np.zeros(len(CLASS_GROUPS) + 1, int))
            c[:len(CLASS_GROUPS)] += np.bincount(rec.arrays["labels"].astype(int), minlength=len(CLASS_GROUPS))
            c[-1] += 1
    # rank by vulnerable road users first, then everything else
    ranked = sorted(counts.items(), key=lambda kv: -(3 * (kv[1][2] + kv[1][3]) + kv[1][0] + kv[1][1]))
    print(f"{'scene':<12}{'frames':>7}{'car':>6}{'truck':>7}{'ped':>6}{'cyc':>6}  description")
    for name, c in ranked[:top]:
        print(f"{name:<12}{c[-1]:>7}{c[0]:>6}{c[1]:>7}{c[2]:>6}{c[3]:>6}  {desc.get(name, '')[:70]}")
    print(f"({len(counts)} validation scenes; box counts are summed over frames)")


def ego_speed_fn(dataroot: Path, scene: str):
    """Ego speed from the CAN pose message (m/s) as a function of absolute time (us); None if unavailable."""
    try:
        from nuscenes.can_bus.can_bus_api import NuScenesCanBus

        from rcf.ego.can_signals import load_scene_can
        can = NuScenesCanBus(dataroot=str(dataroot))
        sc = load_scene_can(can, scene)

        def speed(t_us):
            t = (t_us - sc.t0_us) * 1e-6
            if t < sc.pose_t[0] - 0.5 or t > sc.pose_t[-1] + 0.5:  # hold the edge value for up to 0.5 s
                return None
            return float(np.interp(t, sc.pose_t, sc.pose_vel[:, 0]))
        return speed
    except Exception as e:  # blacklisted scene, missing CAN files ...
        print(f"note: no CAN speed for {scene} ({type(e).__name__})")
        return None


# ----------------------------------------------------------------------------------------------- model
def load_model(path: Path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    name = ckpt["args"]["model"]
    n = len(CLASS_GROUPS)
    if name == "radar":
        from rcf.models.radar_baseline import RadarBaseline
        model = RadarBaseline(num_classes=n)
    elif name == "fusion":
        from rcf.models.fusion import FusionBEV
        model = FusionBEV(num_classes=n, pretrained=False, gate=bool(ckpt.get("args", {}).get("gate", False)))
    else:
        from rcf.models.camera_lss import CameraLSS
        model = CameraLSS(num_classes=n, pretrained=False)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), name, ckpt.get("epoch"), ckpt.get("val", {})


@torch.no_grad()
def infer(model, name, sample, device):
    b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in collate([sample]).items()}
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        if name == "radar":
            hm, reg = model(b["points"], b["point_mask"])
        elif name == "fusion":
            hm, reg, _ = model(b["image"], b["cam_intrinsic"], b["ego_from_cam"], b["points"], b["point_mask"])
        else:
            hm, reg, _ = model(b["image"], b["cam_intrinsic"], b["ego_from_cam"])
    preds = decode(hm, reg, model.grid)[0]
    if device.type == "cuda":
        torch.cuda.synchronize()
    return preds, (time.perf_counter() - t0) * 1e3


# ----------------------------------------------------------------------------------------------- drawing
def render_frame(rec, preds, gt_boxes, gt_labels, title, grid: BevGrid, out: Path, score_thr: float):
    img = np.asarray(Image.open(__import__("io").BytesIO(rec.jpeg)).convert("RGB"))
    K, ego_from_cam = rec.arrays["cam_intrinsic"], rec.arrays["ego_from_cam"]
    radar = rec.arrays["radar"]
    keep = preds[preds[:, 9] >= score_thr]

    fig = plt.figure(figsize=(16, 6.2), facecolor="#111418")
    ax_c = fig.add_axes([0.01, 0.06, 0.60, 0.80])
    ax_b = fig.add_axes([0.62, 0.06, 0.32, 0.80], facecolor="#1a1e24")
    fig.text(0.01, 0.94, title[0], color="white", fontsize=14, weight="bold", va="center")
    fig.text(0.01, 0.895, title[1], color="#b8c0cc", fontsize=10.5, va="center")

    # camera view
    ax_c.imshow(img)
    for b in gt_boxes:
        draw_box_image(ax_c, b, ego_from_cam, K, "white", 0.8, ls=(0, (3, 2)))
    for p in keep:
        cls = CLASS_GROUPS[int(p[10])]
        uv, z = draw_box_image(ax_c, p, ego_from_cam, K, COLOURS[cls], 2.0)
        vis = z > 0.5
        if vis.any():
            top = uv[vis][np.argmin(uv[vis, 1])]
            ax_c.text(top[0], top[1] - 4, f"{cls.replace('_bus', '')} {p[9]:.2f}", color="white", fontsize=7.5,
                      bbox=dict(facecolor=COLOURS[cls], alpha=0.85, pad=1.2, lw=0))
    ax_c.set_xlim(0, img.shape[1])
    ax_c.set_ylim(img.shape[0], 0)
    ax_c.axis("off")

    # bird's-eye view
    for r in range(10, int(grid.x_max) + 1, 10):
        a = np.radians(np.linspace(-60, 60, 80))
        ax_b.plot(*to_plot(r * np.cos(a), r * np.sin(a)), color="#2e343d", lw=0.8)
        ax_b.text(*to_plot(r, -0.5), f"{r} m", color="#59616d", fontsize=7)
    for s in (-1, 1):
        a = np.radians(s * HALF_FOV_DEG)
        ax_b.plot(*to_plot(np.array([0, 60 * np.cos(a)]), np.array([0, 60 * np.sin(a)])), color="#3b434e",
                  lw=0.8, ls="--")
    speed = np.hypot(radar[:, 4], radar[:, 5])
    sc = ax_b.scatter(*to_plot(radar[:, 0], radar[:, 1]), c=np.clip(speed, 0, 15), cmap="viridis", s=5,
                      vmin=0, vmax=15, zorder=2)
    for b in gt_boxes:
        draw_box_bev(ax_b, b, "white", 0.7, ls=(0, (3, 2)))
    for p in keep:
        cls = CLASS_GROUPS[int(p[10])]
        draw_box_bev(ax_b, p, COLOURS[cls], 1.6)
        v = np.hypot(p[7], p[8])
        if v > 0.5:  # arrow = where the object will be in 1 s
            x0, y0 = to_plot(p[0], p[1])
            ax_b.annotate("", xy=to_plot(p[0] + p[7], p[1] + p[8]), xytext=(x0, y0), zorder=4,
                          arrowprops=dict(arrowstyle="->", color=COLOURS[cls], lw=1.6))
            ax_b.text(x0 + 0.8, y0, f"{v * 3.6:.0f} km/h", color=COLOURS[cls], fontsize=7, zorder=5)
    ax_b.add_patch(plt.Rectangle((-0.9, -4.2), 1.8, 4.2, color="#e6e6e6", zorder=3))  # ego car, front at 0
    ax_b.set_xlim(grid.y_min - 1, grid.y_max + 1)
    ax_b.set_ylim(-5, grid.x_max + 1)
    ax_b.set_aspect("equal")
    ax_b.tick_params(colors="#59616d", labelsize=7)
    for s in ax_b.spines.values():
        s.set_color("#2e343d")
    cb = fig.colorbar(sc, ax=ax_b, fraction=0.035, pad=0.01)
    cb.set_label("radar speed (m/s, ego-compensated)", color="#b8c0cc", fontsize=8)
    cb.ax.tick_params(colors="#b8c0cc", labelsize=7)

    # legend
    x = 0.63
    for cls, col in COLOURS.items():
        fig.text(x, 0.025, f"■ {cls.replace('_', '/')}", color=col, fontsize=9)
        x += 0.07
    fig.text(x, 0.025, "┄ ground truth", color="white", fontsize=9)
    fig.savefig(out, dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", default="checkpoints/fusion_aug/best.pt")
    ap.add_argument("--cache", default="/datasets/cache/nuscenes_front_trainval_v1")
    ap.add_argument("--dataroot", default="/datasets/nuscenes")
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--scene")
    ap.add_argument("--list", action="store_true", help="rank validation scenes by content and exit")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--score", type=float, default=0.3, help="detection score threshold for drawing")
    ap.add_argument("--fps", type=float, default=2.0, help="2 = real time (keyframes are 2 Hz)")
    ap.add_argument("--outdir", default="outputs/demo")
    args = ap.parse_args()
    cache, dataroot = Path(args.cache), Path(args.dataroot)

    if args.list:
        list_scenes(cache, dataroot, args.version, args.top)
        return
    if not args.scene:
        raise SystemExit("give --scene NAME (use --list to choose one)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, name, epoch, val = load_model(Path(args.checkpoint), device)
    recs, split = scene_records(cache, args.scene)
    desc = scene_descriptions(dataroot, args.version).get(args.scene, "")
    speed_at = ego_speed_fn(dataroot, args.scene)
    grid = model.grid
    print(f"{name} model (epoch {epoch}, val mAP {val.get('mAP', float('nan')):.3f}) on {device}; "
          f"{args.scene} ({split}): {len(recs)} keyframes")
    if split != "val":
        print("WARNING: this scene was used for training; results look better than they are")

    frames_dir = Path(args.outdir) / args.scene
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)
    use_image = name != "radar"
    lat, n_det = [], []
    t_start = recs[0].meta["cam_timestamp_us"]
    for _ in range(3):  # warm-up: CUDA context, kernel selection, allocator
        infer(model, name, record_to_sample(recs[0], grid, use_image=use_image), device)
    for i, rec in enumerate(recs):
        sample = record_to_sample(rec, grid, use_image=use_image)
        preds, ms = infer(model, name, sample, device)
        lat.append(ms)
        keep = preds[preds[:, 9] >= args.score]
        n_det.append(len(keep))
        t_us = rec.meta["cam_timestamp_us"]
        v = speed_at(t_us) if speed_at else None
        line1 = f"RCF-Front  |  camera + radar fusion  |  {args.scene}"
        line2 = (f"t = {(t_us - t_start) * 1e-6:5.1f} s   frame {i + 1}/{len(recs)}   "
                 f"ego {'%.0f km/h (CAN)' % (v * 3.6) if v is not None else 'n/a'}   "
                 f"detections {len(keep)} (score ≥ {args.score})   "
                 f"model {np.median(lat):.0f} ms ({device.type}, batch 1)   {desc[:60]}")
        render_frame(rec, preds, sample["gt_boxes"], sample["gt_labels"], (line1, line2), grid,
                     frames_dir / f"frame_{i:03d}.png", args.score)
        print(f"  frame {i + 1}/{len(recs)}: {len(keep)} detections, {ms:.0f} ms")

    # animated GIF (downscaled, palette) and MP4 if ffmpeg is available
    frames = sorted(frames_dir.glob("frame_*.png"))
    imgs = [Image.open(f).convert("RGB") for f in frames]
    w = 1100
    small = [im.resize((w, round(im.height * w / im.width)), Image.LANCZOS).convert("P", palette=Image.ADAPTIVE, colors=256)
             for im in imgs]
    gif = Path(args.outdir) / f"{args.scene}.gif"
    small[0].save(gif, save_all=True, append_images=small[1:], duration=int(1000 / args.fps), loop=0)
    outputs = [gif]
    if shutil.which("ffmpeg"):
        mp4 = Path(args.outdir) / f"{args.scene}.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i",
                        str(frames_dir / "frame_%03d.png"), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", str(mp4)], check=True)
        outputs.append(mp4)
    summary = {"scene": args.scene, "split": split, "model": name, "checkpoint": args.checkpoint, "epoch": epoch,
               "frames": len(recs), "score_threshold": args.score,
               "latency_ms_median": float(np.median(lat)) if lat else None,
               "latency_ms_p99": float(np.percentile(lat, 99)) if lat else None,
               "detections_per_frame_mean": float(np.mean(n_det)), "device": str(device)}
    (Path(args.outdir) / f"{args.scene}.json").write_text(json.dumps(summary, indent=2))
    print(f"\nlatency median {summary['latency_ms_median']:.0f} ms, p99 {summary['latency_ms_p99']:.0f} ms "
          f"(GPU forward + box decode, PyTorch bf16, batch 1, after warm-up; excludes JPEG decode and "
          f"pre-processing on the CPU; not the TensorRT target)" if lat else "")
    print("Saved " + ", ".join(str(o) for o in outputs) + f" and {len(frames)} PNG frames in {frames_dir}")


if __name__ == "__main__":
    main()
