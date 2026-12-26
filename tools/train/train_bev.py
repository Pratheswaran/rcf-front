"""Train and evaluate a BEV detector (radar-only, camera-only or camera+radar fusion) on the front-sensor cache.

Same data, targets, head, schedule and evaluator for every model, so the comparison is fair.
Also measures the deployment-relevant numbers: seconds per epoch, samples/s, peak GPU memory.

Examples (inside the dev container):
    python tools/train/train_bev.py --model camera --epochs 10
    python tools/train/train_bev.py --model fusion --epochs 10 --out checkpoints/fusion_plain
    python tools/train/train_bev.py --model fusion --epochs 10 --flip 0.5 --balance --out checkpoints/fusion_aug
    python tools/train/train_bev.py --model fusion --epochs 10 --flip 0.5 --balance --gate \
        --cam-drop 0.1 --radar-drop 0.1 --corrupt 0.3 --out checkpoints/fusion_robust
    python tools/train/train_bev.py --model fusion --epochs 5 --lr 2e-4 --flip 0.5 --balance --gate \
        --cam-drop 0.1 --radar-drop 0.1 --corrupt 0.3 --init checkpoints/fusion_aug/best.pt \
        --out checkpoints/fusion_robust_ft
    python tools/train/train_bev.py --model camera --cache /datasets/cache/nuscenes_front_mini_v1 --smoke --epochs 2
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("TORCH_HOME", str(Path("checkpoints/torch_home").resolve()))  # keep downloaded weights

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from rcf.data.front_zone import CLASS_GROUPS  # noqa: E402
from rcf.eval.detection import evaluate  # noqa: E402
from rcf.models.centerpoint_head import decode, focal_loss, regression_loss  # noqa: E402
from rcf.train.cache_dataset import CacheDataset, collate  # noqa: E402

REG_LOSS_WEIGHT = 0.25
DEPTH_LOSS_WEIGHT = 1.0
DEFAULTS = {"radar": dict(batch=16, lr=2e-3), "camera": dict(batch=8, lr=5e-4), "fusion": dict(batch=8, lr=5e-4)}


def build_model(name, pretrained, gate=False):
    if name == "radar":
        from rcf.models.radar_baseline import RadarBaseline
        return RadarBaseline(num_classes=len(CLASS_GROUPS))
    if name == "fusion":
        from rcf.models.fusion import FusionBEV
        return FusionBEV(num_classes=len(CLASS_GROUPS), pretrained=pretrained, gate=gate)
    from rcf.models.camera_lss import CameraLSS
    return CameraLSS(num_classes=len(CLASS_GROUPS), pretrained=pretrained)


def forward(model, name, b):
    if name == "radar":
        hm, reg = model(b["points"], b["point_mask"])
        return hm, reg, None
    if name == "fusion":
        return model(b["image"], b["cam_intrinsic"], b["ego_from_cam"], b["points"], b["point_mask"])
    return model(b["image"], b["cam_intrinsic"], b["ego_from_cam"])


def compute_repeat_factors(cache_dirs, split, out: Path):
    """Repeat factors for class-balanced sampling (one pass over the labels, saved for reuse)."""
    from rcf.data.sample_cache import iter_shard, list_shards
    from rcf.train.augment import repeat_factors
    f = out / f"repeat_factors_{split}.json"
    if f.exists():
        return json.loads(f.read_text())
    t0 = time.monotonic()
    label_sets = {}
    for d in cache_dirs:
        for shard in list_shards(Path(d)):
            for rec in iter_shard(shard, split=split):
                label_sets[rec.key] = rec.arrays["labels"].tolist()
    rf = repeat_factors(label_sets, len(CLASS_GROUPS))
    f.write_text(json.dumps(rf))
    extra = sum(rf.values()) - len(rf)
    print(f"repeat factors: {len(rf)} samples, +{extra:.0f} repeats per epoch ({time.monotonic() - t0:.0f} s)")
    return rf


def split_count(cache_dirs, split):
    return sum(sum(1 for s in json.loads((Path(d) / "index.json").read_text())["samples"] if s["split"] == split)
               for d in cache_dirs)


def to_device(batch, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


@torch.no_grad()
def run_eval(model, name, loader, device, amp_dtype):
    model.eval()
    preds, gts, labels = [], [], []
    t0 = time.monotonic()
    for batch in loader:
        b = to_device(batch, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            hm, reg, _ = forward(model, name, b)
        preds += decode(hm, reg, model.grid)
        gts += batch["gt_boxes"]
        labels += batch["gt_labels"]
    res = evaluate(preds, gts, labels)
    res["eval_seconds"] = time.monotonic() - t0
    model.train()
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", choices=("radar", "camera", "fusion"), required=True)
    ap.add_argument("--cache", nargs="+", default=["/datasets/cache/nuscenes_front_trainval_v1"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--limit-val", type=int, default=None)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--flip", type=float, default=0.0, help="probability of left-right mirror augmentation")
    ap.add_argument("--balance", action="store_true", help="repeat-factor sampling for rare classes")
    ap.add_argument("--gate", action="store_true", help="fusion only: per-cell reliability gate")
    ap.add_argument("--cam-drop", type=float, default=0.0, help="probability of a dropped camera frame")
    ap.add_argument("--radar-drop", type=float, default=0.0, help="probability of dropped radar data")
    ap.add_argument("--corrupt", type=float, default=0.0, help="probability of a random corruption (sev 1-5)")
    ap.add_argument("--init", default=None,
                    help="start from this checkpoint (fine-tuning); new layers such as the gate start fresh")
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true", help="use the mini splits (mini_train / mini_val)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    batch_size = args.batch or DEFAULTS[args.model]["batch"]
    lr = args.lr or DEFAULTS[args.model]["lr"]
    out = Path(args.out or f"checkpoints/{args.model}_baseline")
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None
    train_split, val_split = ("mini_train", "mini_val") if args.smoke else ("train", "val")
    use_image = args.model in ("camera", "fusion")
    repeat = compute_repeat_factors(args.cache, train_split, out) if args.balance else None
    train_ds = CacheDataset(args.cache, train_split, shuffle=True, seed=args.seed, limit=args.limit_train,
                            use_image=use_image, flip_prob=args.flip, repeat=repeat,
                            robust={"cam_drop": args.cam_drop, "radar_drop": args.radar_drop,
                                    "corrupt": args.corrupt} if (args.cam_drop or args.radar_drop or args.corrupt)
                            else None)
    val_ds = CacheDataset(args.cache, val_split, limit=args.limit_val, use_image=use_image)
    n_train = args.limit_train or split_count(args.cache, train_split)
    if repeat and not args.limit_train:
        n_train = int(round(sum(repeat.values())))
    n_val = args.limit_val or split_count(args.cache, val_split)
    kw = dict(batch_size=batch_size, num_workers=args.workers, collate_fn=collate,
              pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)
    train_loader, val_loader = DataLoader(train_ds, **kw), DataLoader(val_ds, **kw)

    if args.gate and args.model != "fusion":
        raise SystemExit("--gate needs --model fusion")
    model = build_model(args.model, pretrained=not args.no_pretrained, gate=args.gate)
    if args.init:
        init = torch.load(args.init, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(init["model"], strict=False)
        if unexpected:
            raise SystemExit(f"--init checkpoint has layers this model lacks: {unexpected[:5]}")
        print(f"initialised from {args.init} (epoch {init.get('epoch')}, val mAP "
              f"{init.get('val', {}).get('mAP', float('nan')):.3f}); new layers: "
              f"{sorted({k.split('.')[0] for k in missing}) or 'none'} ({len(missing)} tensors)")
    model = model.to(device)
    params = sum(p.numel() for p in model.parameters())
    steps_per_epoch = max(1, math.ceil(n_train / batch_size))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps_per_epoch * args.epochs + 10,
                                                pct_start=0.3)
    print(f"{args.model} model on {torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu'}: "
          f"{params / 1e6:.2f} M parameters, batch {batch_size}, lr {lr}, train {n_train} / val {n_val}, "
          f"{steps_per_epoch} steps/epoch")

    history, best = [], -1.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, args.epochs + 1):
        train_ds.set_epoch(epoch)
        t0, seen, step = time.monotonic(), 0, 0
        sums = {"heatmap": 0.0, "reg": 0.0, "depth": 0.0}
        for batch in train_loader:
            b = to_device(batch, device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                hm, reg, dl = forward(model, args.model, b)
            l_hm = focal_loss(hm, b["heatmap"])
            l_reg = regression_loss(reg, b["ind"], b["mask"], b["reg"])
            loss = l_hm + REG_LOSS_WEIGHT * l_reg
            if dl is not None:
                from rcf.models.camera_lss import depth_loss
                l_d = depth_loss(dl, b["depth_target"])
                loss = loss + DEPTH_LOSS_WEIGHT * l_d
                sums["depth"] += l_d.item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            if sched.last_epoch < sched.total_steps - 1:
                sched.step()
            step += 1
            seen += len(batch["keys"])
            sums["heatmap"] += l_hm.item()
            sums["reg"] += l_reg.item()
            if step % 200 == 0:
                el = time.monotonic() - t0
                print(f"  epoch {epoch} step {step}/{steps_per_epoch}  " + "  ".join(
                    f"{k} {v / step:.3f}" for k, v in sums.items() if v) +
                      f"  {seen / el:.0f} samples/s, epoch ETA {(steps_per_epoch - step) * el / step / 60:.1f} min")
        dt = time.monotonic() - t0
        rec = {"epoch": epoch, **{f"loss_{k}": v / max(step, 1) for k, v in sums.items()}, "epoch_seconds": dt,
               "samples_per_second": seen / dt,
               "peak_gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None}
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            ev = run_eval(model, args.model, val_loader, device, amp_dtype)
            rec["val"] = ev
            print(f"epoch {epoch}: {dt:.0f} s ({seen / dt:.0f} samples/s), val mAP {ev['mAP']:.3f}, "
                  f"VRU recall@0.1FP {ev['vru_recall_at_0.1fp']:.3f}, " +
                  ", ".join(f"{c} {ev['per_class'][c]['map']:.3f}" for c in CLASS_GROUPS))
            if ev["mAP"] > best:
                best = ev["mAP"]
                torch.save({"model": model.state_dict(), "epoch": epoch, "val": ev, "args": vars(args)},
                           out / "best.pt")
        else:
            print(f"epoch {epoch}: {dt:.0f} s ({seen / dt:.0f} samples/s), " +
                  ", ".join(f"{k} {v / max(step, 1):.3f}" for k, v in sums.items() if v))
        history.append(rec)
        (out / "history.json").write_text(json.dumps(history, indent=2))

    best_rec = max((h for h in history if "val" in h), key=lambda h: h["val"]["mAP"])
    report = {"model": args.model, "flip": args.flip, "balance": args.balance, "parameters": params,
              "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None, "epochs": args.epochs,
              "batch": batch_size, "lr": lr, "best_epoch": best_rec["epoch"], "best_val": best_rec["val"],
              "mean_epoch_seconds": float(np.mean([h["epoch_seconds"] for h in history])),
              "mean_samples_per_second": float(np.mean([h["samples_per_second"] for h in history])),
              "peak_gpu_mem_gb": max((h["peak_gpu_mem_gb"] or 0) for h in history)}
    (out / "report.json").write_text(json.dumps(report, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    ep = [h["epoch"] for h in history]
    for k in ("heatmap", "reg", "depth"):
        if any(h[f"loss_{k}"] for h in history):
            axes[0].plot(ep, [h[f"loss_{k}"] for h in history], label=k)
    axes[0].set(title=f"{args.model}: training loss", xlabel="epoch")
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
    print(f"\n{args.model} (flip {args.flip}, balance {args.balance}, gate {args.gate}, cam-drop {args.cam_drop}, "
          f"radar-drop {args.radar_drop}, corrupt {args.corrupt}): {params / 1e6:.2f} M params, {report['mean_epoch_seconds']:.0f} s/epoch "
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
