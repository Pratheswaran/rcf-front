"""Robustness matrix: every model x every triggering condition (corruption) x severity, on validation frames.

Evaluates already-trained models only (no retraining). For each validation keyframe (every --stride-th),
each corruption from rcf.corruptions is applied at the chosen severities with a fixed seed, so all models
see exactly the same corrupted inputs. A model is only re-run on corruptions of a sensor it uses (the
radar-only model is unaffected by camera corruptions and vice versa).

Reports mAP and VRU recall per cell, retention = corrupted / clean, and the REQ_SYS_012 check
(retain >= 80 % of nominal mAP for every single-sensor corruption at severity 3) for the chosen model.

Example (inside the dev container, GPU, roughly 10-15 min with the defaults):
    python tools/eval/robustness_matrix.py
    python tools/eval/robustness_matrix.py --examples-only     # just save example images of each corruption
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "perception"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, IterableDataset, get_worker_info  # noqa: E402

from rcf.corruptions import CORRUPTIONS, apply  # noqa: E402
from rcf.data.front_zone import CLASS_GROUPS  # noqa: E402
from rcf.data.sample_cache import iter_shard, list_shards  # noqa: E402
from rcf.eval.detection import evaluate  # noqa: E402
from rcf.models.bev import BevGrid  # noqa: E402
from rcf.models.centerpoint_head import decode  # noqa: E402
from rcf.train.cache_dataset import collate, record_to_sample  # noqa: E402

REQ_RETENTION = 0.80
REQ_SEVERITY = 3
SENSORS = {"radar": {"radar"}, "camera": {"camera"}, "fusion": {"radar", "camera"}}


def _identity(x):
    return x   # keep numpy arrays (the default would convert them to tensors)


def variant_list(severities):
    out = [("clean", 0)]
    for name, c in CORRUPTIONS.items():
        for sev in ([severities[0]] if c.binary else severities):
            out.append((name, sev))
    return out


class CorruptedFrames(IterableDataset):
    """Yields (frame_id, gt_boxes, gt_labels, {variant: sample}) for every stride-th validation keyframe."""

    def __init__(self, cache, stride, variants, grid):
        self.shards = list_shards(Path(cache))
        self.stride, self.variants, self.grid = stride, variants, grid

    def __iter__(self):
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        count = -1
        for si, shard in enumerate(self.shards):
            for rec in iter_shard(shard, split="val"):
                count += 1
                if count % self.stride or (count // self.stride) % nw != wid:
                    continue
                fid = count // self.stride
                base = record_to_sample(rec, self.grid, use_image=True)
                samples = {}
                for vi, (name, sev) in enumerate(self.variants):
                    if name == "clean":
                        samples[(name, sev)] = base
                    else:
                        rng = np.random.default_rng(fid * 1000 + vi)
                        samples[(name, sev)] = apply(base, name, sev, rng)
                yield fid, base["gt_boxes"], base["gt_labels"], samples


def load_model(path: Path, kind: str, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    n = len(CLASS_GROUPS)
    if kind == "radar":
        from rcf.models.radar_baseline import RadarBaseline
        model = RadarBaseline(num_classes=n)
    elif kind == "fusion":
        from rcf.models.fusion import FusionBEV
        model = FusionBEV(num_classes=n, pretrained=False, gate=bool(ckpt.get("args", {}).get("gate", False)))
    else:
        from rcf.models.camera_lss import CameraLSS
        model = CameraLSS(num_classes=n, pretrained=False)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt.get("val", {})


@torch.no_grad()
def predict(model, kind, samples, device, batch):
    out = []
    for i in range(0, len(samples), batch):
        b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in collate(samples[i:i + batch]).items()}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if kind == "radar":
                hm, reg = model(b["points"], b["point_mask"])
            elif kind == "fusion":
                hm, reg, _ = model(b["image"], b["cam_intrinsic"], b["ego_from_cam"], b["points"], b["point_mask"])
            else:
                hm, reg, _ = model(b["image"], b["cam_intrinsic"], b["ego_from_cam"])
        out += decode(hm, reg, model.grid)
    return out


def save_examples(cache, grid, out: Path):
    """One validation frame under every camera corruption (severity 1/3/5) and every radar corruption."""
    rec = next(r for s in list_shards(Path(cache)) for r in iter_shard(s, split="val"))
    base = record_to_sample(rec, grid, use_image=True)
    cams = [c for c in CORRUPTIONS.values() if c.sensor == "camera"]
    fig, axes = plt.subplots(len(cams), 3, figsize=(12, 2.2 * len(cams)))
    for r, c in enumerate(cams):
        for k, sev in enumerate((1, 3, 5)):
            s = apply(base, c.name, sev, np.random.default_rng(7))
            axes[r, k].imshow(s["image"].transpose(1, 2, 0))
            axes[r, k].set_title(f"{c.tc_id} {c.name}  sev {sev} ({c.levels[sev - 1]} {c.unit})", fontsize=8)
            axes[r, k].axis("off")
    fig.tight_layout()
    fig.savefig(out / "examples_camera.png", dpi=80)
    plt.close(fig)
    rads = [c for c in CORRUPTIONS.values() if c.sensor == "radar"]
    fig, axes = plt.subplots(1, len(rads) + 1, figsize=(3 * (len(rads) + 1), 3.6), sharey=True)
    for ax, (title, s) in zip(axes, [("clean", base)] + [(f"{c.tc_id} {c.name}\nsev 3",
                                                          apply(base, c.name, 3, np.random.default_rng(7)))
                                                         for c in rads]):
        r = s["radar"]
        ax.scatter(-r[:, 1], r[:, 0], s=4, c=np.hypot(r[:, 4], r[:, 5]), cmap="viridis", vmin=0, vmax=10)
        for b in base["gt_boxes"]:
            ax.plot(-b[1], b[0], "r+", ms=6)
        ax.set_title(title, fontsize=8)
        ax.set_xlim(-26, 26)
        ax.set_ylim(0, 52)
        ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(out / "examples_radar.png", dpi=80)
    plt.close(fig)
    print(f"Saved {out}/examples_camera.png and examples_radar.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", default="/datasets/cache/nuscenes_front_trainval_v1")
    ap.add_argument("--models", nargs="+", default=["radar=checkpoints/radar_baseline/best.pt",
                                                     "camera=checkpoints/camera_baseline/best.pt",
                                                     "fusion=checkpoints/fusion_aug/best.pt"])
    ap.add_argument("--check", default="fusion", help="model checked against REQ_SYS_012")
    ap.add_argument("--stride", type=int, default=10, help="every n-th validation keyframe")
    ap.add_argument("--severities", type=int, nargs="+", default=[1, 3, 5])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="outputs/robustness")
    ap.add_argument("--examples-only", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    grid = BevGrid()
    save_examples(args.cache, grid, out)
    if args.examples_only:
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {}
    for spec in args.models:
        kind, path = spec.split("=", 1)
        models[kind] = load_model(Path(path), kind, device)
        print(f"{kind}: {path} (training val mAP {models[kind][1].get('mAP', float('nan')):.3f})")
    variants = variant_list(sorted(args.severities))
    print(f"{len(variants)} conditions (clean + {len(CORRUPTIONS)} corruptions at severities {args.severities}), "
          f"every {args.stride}th validation keyframe, seeded")

    preds = {k: {v: [] for v in variants} for k in models}
    gts, labels = [], []
    order = []
    loader = DataLoader(CorruptedFrames(args.cache, args.stride, variants, grid), batch_size=None,
                        collate_fn=_identity, num_workers=args.workers)
    t0 = time.monotonic()
    for n, (fid, g, l, samples) in enumerate(loader, 1):
        order.append(fid)
        gts.append(g)
        labels.append(l)
        for kind, (model, _) in models.items():
            used = [v for v in variants if v[0] == "clean" or CORRUPTIONS[v[0]].sensor in SENSORS[kind]]
            for v, p in zip(used, predict(model, kind, [samples[v] for v in used], device, args.batch)):
                preds[kind][v].append(p)
        if n % 50 == 0:
            el = time.monotonic() - t0
            print(f"  {n} frames, {n / el:.2f} frames/s")
    print(f"{len(order)} frames in {time.monotonic() - t0:.0f} s; evaluating ...")

    res = {"frames": len(order), "stride": args.stride, "severities": args.severities, "models": {}}
    for kind in models:
        clean = evaluate(preds[kind][("clean", 0)], gts, labels)
        cells = {"clean": {"mAP": clean["mAP"], "vru": clean["vru_recall_at_0.1fp"]}}
        for name, c in CORRUPTIONS.items():
            if c.sensor not in SENSORS[kind]:
                continue
            for sev in args.severities:
                v = (name, args.severities[0] if c.binary else sev)
                if v not in preds[kind] or not preds[kind][v]:
                    continue
                if f"{name}@{v[1]}" not in cells:
                    e = evaluate(preds[kind][v], gts, labels)
                    cells[f"{name}@{v[1]}"] = {"mAP": e["mAP"], "vru": e["vru_recall_at_0.1fp"]}
                cells[f"{name}@{sev}"] = cells[f"{name}@{v[1]}"]
        for k, cell in cells.items():
            cell["retention"] = cell["mAP"] / clean["mAP"] if clean["mAP"] > 0 else float("nan")
            cell["vru_retention"] = cell["vru"] / clean["vru_recall_at_0.1fp"] \
                if clean["vru_recall_at_0.1fp"] > 0 else float("nan")
        res["models"][kind] = cells

    # REQ_SYS_012 check
    chk = res["models"].get(args.check, {})
    verdicts = {}
    for name, c in CORRUPTIONS.items():
        key = f"{name}@{REQ_SEVERITY}"
        if key in chk:
            verdicts[name] = chk[key]["retention"] >= REQ_RETENTION
    res["req_sys_012"] = {"model": args.check, "severity": REQ_SEVERITY, "threshold": REQ_RETENTION,
                          "pass": verdicts, "overall_pass": bool(verdicts) and all(verdicts.values())}
    (out / "robustness_matrix.json").write_text(json.dumps(res, indent=2))

    # table
    kinds = list(models)
    print(f"\nmAP retention (corrupted / clean) at severities {args.severities}")
    head = f"  {'condition':<26}" + "".join(f"{k:>{8 * len(args.severities)}}" for k in kinds)
    print(head)
    print(f"  {'clean mAP':<26}" + "".join(f"{res['models'][k]['clean']['mAP']:>{8 * len(args.severities)}.3f}"
                                         for k in kinds))
    for name, c in CORRUPTIONS.items():
        row = f"  {c.tc_id + ' ' + name:<26}"
        for k in kinds:
            for sev in args.severities:
                cell = res["models"][k].get(f"{name}@{sev}")
                row += f"{cell['retention']:>8.2f}" if cell else f"{'-':>8}"
        print(row)
    print(f"\nREQ_SYS_012 ({args.check}, severity {REQ_SEVERITY}, retention >= {REQ_RETENTION:.0%}): " +
          ", ".join(f"{n} {'PASS' if p else 'FAIL'}" for n, p in verdicts.items()))
    print(f"Overall: {'PASS' if res['req_sys_012']['overall_pass'] else 'FAIL'}")

    # heatmap
    cols = [(k, s) for k in kinds for s in args.severities]
    rows = list(CORRUPTIONS)
    m = np.full((len(rows), len(cols)), np.nan)
    for i, name in enumerate(rows):
        for j, (k, s) in enumerate(cols):
            cell = res["models"][k].get(f"{name}@{s}")
            if cell:
                m[i, j] = cell["retention"]
    fig, ax = plt.subplots(figsize=(1.0 * len(cols) + 3, 0.45 * len(rows) + 1.8))
    im = ax.imshow(m, cmap="RdYlGn", vmin=0, vmax=1.1, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(cols)):
            if not np.isnan(m[i, j]):
                ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(len(cols)), [f"{k}\nsev {s}" for k, s in cols], fontsize=7)
    ax.set_yticks(range(len(rows)), [f"{CORRUPTIONS[r].tc_id} {r}" for r in rows], fontsize=7)
    for j in range(len(args.severities), len(cols), len(args.severities)):
        ax.axvline(j - 0.5, color="k", lw=1.5)
    ax.set_title(f"mAP retention under corruption ({len(order)} val frames; blank = sensor not used; "
                 f"REQ_SYS_012: >= {REQ_RETENTION} at sev {REQ_SEVERITY})", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(out / "robustness_matrix.png", dpi=110)
    print(f"Saved {out}/robustness_matrix.json and .png")


if __name__ == "__main__":
    main()
