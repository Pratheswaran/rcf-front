"""Week 4: train and evaluate the radar-only BEV baseline on the front-sensor cache.

Measures what the plan asks for besides accuracy: time per epoch, samples/s and peak GPU memory
(the training must fit the 8 GB RTX 4060).

Example (inside the dev container):
    python tools/train/train_radar_baseline.py --epochs 12
    python tools/train/train_radar_baseline.py --cache /datasets/cache/nuscenes_front_mini_v1 --epochs 2 --smoke
"""
import argparse
import json
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from rcf.data.front_zone import CLASS_GROUPS  # noqa: E402
from rcf.eval.detection import evaluate  # noqa: E402
from rcf.models.centerpoint_head import decode, focal_loss, regression_loss  # noqa: E402
from rcf.models.radar_baseline import RadarBaseline  # noqa: E402
from rcf.train.cache_dataset import CacheDataset, collate  # noqa: E402

REG_LOSS_WEIGHT = 0.25


def split_count(cache_dirs, split):
    n = 0
    for d in cache_dirs:
        idx = json.loads((Path(d) / "index.json").read_text())
        n += sum(1 for s in idx["samples"] if s["split"] == split)
    return n


def to_device(batch, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


@torch.no_grad()
def run_eval(model, loader, device, amp_dtype):
    model.eval()
    preds, gts, labels = [], [], []
    t0 = time.monotonic()
    for batch in loader:
        b = to_device(batch, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            hm, reg = model(b["points"], b["point_mask"])
        preds += decode(hm, reg, model.grid)
        gts += batch["gt_boxes"]
        labels += batch["gt_labels"]
    res = evaluate(preds, gts, labels)
    res["eval_seconds"] = time.monotonic() - t0
    model.train()
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", nargs="+", default=["/datasets/cache/nuscenes_front_trainval_v1"])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--limit-val", type=int, default=None)
    ap.add_argument("--out", default="checkpoints/radar_baseline")
    ap.add_argument("--smoke", action="store_true", help="tiny run on any cache (mini has no 'train' split name)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None
    train_split, val_split = ("mini_train", "mini_val") if args.smoke else ("train", "val")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_ds = CacheDataset(args.cache, train_split, shuffle=True, seed=args.seed, limit=args.limit_train)
    val_ds = CacheDataset(args.cache, val_split, shuffle=False, limit=args.limit_val)
    n_train = args.limit_train or split_count(args.cache, train_split)
    n_val = args.limit_val or split_count(args.cache, val_split)
    kw = dict(batch_size=args.batch, num_workers=args.workers, collate_fn=collate, pin_memory=device.type == "cuda",
              persistent_workers=args.workers > 0)
    train_loader = DataLoader(train_ds, **kw)
    val_loader = DataLoader(val_ds, **kw)

    model = RadarBaseline(num_classes=len(CLASS_GROUPS)).to(device)
    params = sum(p.numel() for p in model.parameters())
    steps_per_epoch = max(1, math.ceil(n_train / args.batch))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps_per_epoch * args.epochs + 10,
                                                pct_start=0.3)
    print(f"device {device} ({torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu'}), "
          f"{params / 1e6:.2f} M parameters, train {n_train} / val {n_val} samples, {steps_per_epoch} steps/epoch")

    history, best = [], -1.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, args.epochs + 1):
        train_ds.set_epoch(epoch)
        t0, seen, run_hm, run_reg, step = time.monotonic(), 0, 0.0, 0.0, 0
        for batch in train_loader:
            b = to_device(batch, device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                hm, reg = model(b["points"], b["point_mask"])
            l_hm = focal_loss(hm, b["heatmap"])
            l_reg = regression_loss(reg, b["ind"], b["mask"], b["reg"])
            loss = l_hm + REG_LOSS_WEIGHT * l_reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            if sched.last_epoch < sched.total_steps - 1:
                sched.step()
            step += 1
            seen += len(batch["keys"])
            run_hm += l_hm.item()
            run_reg += l_reg.item()
            if step % 200 == 0:
                print(f"  epoch {epoch} step {step}/{steps_per_epoch}  heatmap {run_hm / step:.3f}  "
                      f"reg {run_reg / step:.3f}  lr {sched.get_last_lr()[0]:.2e}")
        dt = time.monotonic() - t0
        rec = {"epoch": epoch, "loss_heatmap": run_hm / max(step, 1), "loss_reg": run_reg / max(step, 1),
               "epoch_seconds": dt, "samples_per_second": seen / dt,
               "peak_gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None}
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            ev = run_eval(model, val_loader, device, amp_dtype)
            rec["val"] = ev
            print(f"epoch {epoch}: {dt:.0f} s ({seen / dt:.0f} samples/s), val mAP {ev['mAP']:.3f}, "
                  f"VRU recall@0.1FP {ev['vru_recall_at_0.1fp']:.3f}, " + ", ".join(
                      f"{c} {ev['per_class'][c]['map']:.3f}" for c in CLASS_GROUPS))
            if ev["mAP"] > best:
                best = ev["mAP"]
                torch.save({"model": model.state_dict(), "epoch": epoch, "val": ev, "args": vars(args)},
                           out / "best.pt")
        else:
            print(f"epoch {epoch}: {dt:.0f} s ({seen / dt:.0f} samples/s), loss {rec['loss_heatmap']:.3f} + "
                  f"{REG_LOSS_WEIGHT} x {rec['loss_reg']:.3f}")
        history.append(rec)
        (out / "history.json").write_text(json.dumps(history, indent=2))

    final = next(h for h in reversed(history) if "val" in h)
    best_rec = max((h for h in history if "val" in h), key=lambda h: h["val"]["mAP"])
    report = {"model": "radar_baseline", "parameters": params, "device": str(device),
              "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
              "epochs": args.epochs, "batch": args.batch, "best_epoch": best_rec["epoch"],
              "best_val": best_rec["val"], "final_val": final["val"],
              "mean_epoch_seconds": float(np.mean([h["epoch_seconds"] for h in history])),
              "mean_samples_per_second": float(np.mean([h["samples_per_second"] for h in history])),
              "peak_gpu_mem_gb": max((h["peak_gpu_mem_gb"] or 0) for h in history)}
    (out / "report.json").write_text(json.dumps(report, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    ep = [h["epoch"] for h in history]
    axes[0].plot(ep, [h["loss_heatmap"] for h in history], label="heatmap (focal)")
    axes[0].plot(ep, [h["loss_reg"] for h in history], label="regression (L1)")
    axes[0].set(title="training loss", xlabel="epoch")
    axes[0].legend()
    ev_ep = [h["epoch"] for h in history if "val" in h]
    axes[1].plot(ev_ep, [h["val"]["mAP"] for h in history if "val" in h], "k-o", label="mAP")
    for c in CLASS_GROUPS:
        axes[1].plot(ev_ep, [h["val"]["per_class"][c]["map"] for h in history if "val" in h], "--", label=c)
    axes[1].plot(ev_ep, [h["val"]["vru_recall_at_0.1fp"] for h in history if "val" in h], ":", label="VRU recall@0.1FP")
    axes[1].set(title="validation (front zone)", xlabel="epoch", ylim=(0, 1))
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=110)

    b = report["best_val"]
    print(f"\nRadar-only baseline: {params / 1e6:.2f} M params, {report['mean_epoch_seconds']:.0f} s/epoch "
          f"({report['mean_samples_per_second']:.0f} samples/s), peak GPU memory {report['peak_gpu_mem_gb']:.2f} GB")
    print(f"Best epoch {report['best_epoch']}: mAP {b['mAP']:.3f}, VRU recall@0.1FP/frame {b['vru_recall_at_0.1fp']:.3f}")
    print(f"  {'class':<11}{'GT':>7}{'mAP':>7}" + "".join(f"{'AP@' + k:>9}" for k in b["per_class"]["car"]["ap"])
          + f"{'ATE m':>8}{'AVE m/s':>9}")
    for c in CLASS_GROUPS:
        r = b["per_class"][c]
        print(f"  {c:<11}{r['gt']:>7}{r['map']:>7.3f}" + "".join(f"{v:>9.3f}" for v in r["ap"].values())
              + f"{r.get('ate_m', float('nan')):>8.2f}{r.get('ave_mps', float('nan')):>9.2f}")
    print(f"Saved {out}/best.pt, history.json, report.json, curves.png")


if __name__ == "__main__":
    main()
