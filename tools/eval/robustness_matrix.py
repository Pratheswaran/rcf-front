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
from rcf.monitor import FALLBACK_CAMERA, FALLBACK_RADAR, assess, model_for_mode  # noqa: E402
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
    """Yields (frame_id, gt_boxes, gt_labels, {variant: sample}, {variant: health}) for every stride-th
    validation keyframe."""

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
                health = {v: assess(smp) for v, smp in samples.items()}
                yield fid, base["gt_boxes"], base["gt_labels"], samples, health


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
def predict(model, kind, samples, device, batch, gates=None):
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
        if gates is not None and getattr(model, "last_gate", None) is not None:
            gates += model.last_gate.float().mean(dim=(2, 3)).cpu().tolist()   # [camera, radar] per sample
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
    ap.add_argument("--supervised", action="store_true",
                    help="add the monitored system (health monitor + fallback, ADR-0011); needs radar, camera "
                         "and fusion models")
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

    if args.supervised and not {"radar", "camera", "fusion"} <= set(models):
        raise SystemExit("--supervised needs radar=, camera= and fusion= models")
    preds = {k: {v: [] for v in variants} for k in models}
    health = {v: [] for v in variants}
    gates = {v: [] for v in variants}
    gts, labels = [], []
    order = []
    loader = DataLoader(CorruptedFrames(args.cache, args.stride, variants, grid), batch_size=None,
                        collate_fn=_identity, num_workers=args.workers)
    t0 = time.monotonic()
    for n, (fid, g, l, samples, hl) in enumerate(loader, 1):
        order.append(fid)
        gts.append(g)
        labels.append(l)
        for v in variants:
            health[v].append(hl[v])
        for kind, (model, _) in models.items():
            used = [v for v in variants if v[0] == "clean" or CORRUPTIONS[v[0]].sensor in SENSORS[kind]]
            gl = [] if kind == "fusion" else None
            for v, p in zip(used, predict(model, kind, [samples[v] for v in used], device, args.batch, gl)):
                preds[kind][v].append(p)
            if gl:
                for v, gv in zip(used, gl):
                    gates[v].append(gv)
        if n % 50 == 0:
            el = time.monotonic() - t0
            print(f"  {n} frames, {n / el:.2f} frames/s")
    print(f"{len(order)} frames in {time.monotonic() - t0:.0f} s; evaluating ...")

    modes = {}
    if args.supervised:   # monitored system: per frame, the model chosen by the health monitor
        preds["supervised"] = {v: [] for v in variants}
        for v in variants:
            sensor = None if v[0] == "clean" else CORRUPTIONS[v[0]].sensor
            counts = {}
            for i, h in enumerate(health[v]):
                kind = model_for_mode(h["mode"])
                counts[h["mode"]] = counts.get(h["mode"], 0) + 1
                if kind is None:
                    preds["supervised"][v].append(preds["fusion"][("clean", 0)][i][:0])
                    continue
                src = v if (sensor is None or sensor in SENSORS[kind]) else ("clean", 0)
                preds["supervised"][v].append(preds[kind][src][i])
            modes[f"{v[0]}@{v[1]}"] = {k: c / len(health[v]) for k, c in counts.items()}
        models["supervised"] = (None, {})
        SENSORS["supervised"] = {"radar", "camera"}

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

    res["monitor_modes"] = modes
    res["gate_mean"] = {f"{v[0]}@{v[1]}": np.mean(g, axis=0).tolist() for v, g in gates.items() if g}
    res["health_examples"] = {f"{v[0]}@{v[1]}": {k: float(np.median([h["camera"][k] for h in health[v]
                                                                      if h["camera"]]))
                                                 for k in ("std", "featureless_frac", "sharpness", "dark_frac")}
                              for v in variants if any(h["camera"] for h in health[v])}

    # REQ_SYS_012 check
    chk = res["models"].get(args.check, {})
    verdicts = {}
    for name, c in CORRUPTIONS.items():
        key = f"{name}@{REQ_SEVERITY}"
        if key in chk:
            verdicts[name] = chk[key]["retention"] >= REQ_RETENTION
    res["req_sys_012"] = {"model": args.check, "severity": REQ_SEVERITY, "threshold": REQ_RETENTION,
                          "pass": verdicts, "overall_pass": bool(verdicts) and all(verdicts.values())}
    if args.supervised:
        sev = args.severities[0]
        cam_lost = res["models"]["supervised"][f"cam_frame_loss@{sev}"]["mAP"]
        rad_lost = res["models"]["supervised"][f"rad_loss@{sev}"]["mAP"]
        ref_r, ref_c = res["models"]["radar"]["clean"]["mAP"], res["models"]["camera"]["clean"]["mAP"]
        clean_modes = modes.get("clean@0", {})
        res["req_sys_017"] = {"camera_lost_mAP": cam_lost, "radar_only_mAP": ref_r,
                              "radar_lost_mAP": rad_lost, "camera_only_mAP": ref_c,
                              "false_fallback_rate_clean": sum(f for m, f in clean_modes.items()
                                                               if m not in ("NOMINAL", "DEGRADED")),
                              "pass": bool(cam_lost >= ref_r - 1e-9 and rad_lost >= ref_c - 1e-9)}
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
    if args.supervised:
        print(f"\nHealth monitor: share of frames per mode (severity {REQ_SEVERITY}; binary conditions once)")
        names = ["NOMINAL", "DEGRADED", "FALLBACK_RADAR", "FALLBACK_CAMERA", "UNAVAILABLE"]
        print(f"  {'condition':<26}" + "".join(f"{m[:12]:>13}" for m in names) + "   cam gate  radar gate")
        for key in ["clean@0"] + [f"{n}@{args.severities[0] if c.binary else REQ_SEVERITY}"
                                   for n, c in CORRUPTIONS.items()]:
            if key not in modes:
                continue
            g = res["gate_mean"].get(key, [float("nan")] * 2)
            print(f"  {key.split('@')[0]:<26}" + "".join(f"{modes[key].get(m, 0):>13.2f}" for m in names)
                  + f"{g[0]:>11.2f}{g[1]:>12.2f}")
        r = res["req_sys_017"]
        print(f"\nREQ_SYS_017 (monitored system): camera lost {r['camera_lost_mAP']:.3f} vs radar-only "
              f"{r['radar_only_mAP']:.3f}; radar lost {r['radar_lost_mAP']:.3f} vs camera-only "
              f"{r['camera_only_mAP']:.3f}; false fallbacks on clean frames {r['false_fallback_rate_clean']:.1%} "
              f"-> {'PASS' if r['pass'] else 'FAIL'}")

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
