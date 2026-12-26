"""Feasibility test: can the front camera tell a wet (rainy) road from a dry one?

Follows the grip study's negative result (passive tyre slip cannot see a wet road). Weak labels:
a scene counts as "wet" if its nuScenes description mentions rain. Official train/val split (by scene),
every --stride-th keyframe to limit correlated frames. Features: frozen ImageNet ResNet-18 (global pool),
logistic regression on top (a "linear probe"), compared with a trivial brightness/colour baseline.

GO criteria, fixed before looking at the result (scene-level AUROC on validation scenes):
  overall            CNN AUROC >= 0.85
  within vehicle     CNN AUROC >= 0.80 inside n008 (Boston, where most rain scenes are): not just "which city"
  beyond brightness  CNN beats the brightness baseline by >= 0.10 inside n008: not just "dark / grey image"
  day and night      CNN AUROC >= 0.75 within day-only and within night-only val scenes (if >= 3 wet scenes)

Leak check (--split day): instead of the official scene split, 5-fold cross-validation where all scenes
recorded on the same day by the same vehicle stay in the same fold, so the classifier is always tested on
rainy days it has never seen (scenes from one drive share light, streets and weather).

Example (inside the dev container; uses the GPU briefly, fine to run next to training):
    python tools/perception/wetness_feasibility.py                 # official scene split
    python tools/perception/wetness_feasibility.py --split day     # leak check: unseen days only
"""
import argparse
import io
import json
import os
from pathlib import Path

os.environ.setdefault("TORCH_HOME", str(Path("checkpoints/torch_home").resolve()))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torchvision  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from rcf.data.sample_cache import iter_shard, list_shards  # noqa: E402

SIZE = (224, 400)  # H, W
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def brightness_features(img: np.ndarray) -> np.ndarray:
    """Trivial baseline: global and road-region (lower half) brightness, contrast, saturation."""
    x = img.astype(np.float32) / 255.0
    hsv = np.asarray(Image.fromarray(img).convert("HSV"), dtype=np.float32) / 255.0
    low = x[x.shape[0] // 2:]
    return np.array([x.mean(), x.std(), hsv[..., 1].mean(), hsv[..., 2].mean(), low.mean(), low.std(),
                     *x.reshape(-1, 3).mean(0)], np.float32)


def scene_auc(probs, labels, scenes, mask=None):
    """Average frame probabilities per scene, then AUROC over scenes."""
    idx = np.arange(len(probs)) if mask is None else np.where(mask)[0]
    per = {}
    for i in idx:
        per.setdefault(scenes[i], []).append((probs[i], labels[i]))
    p = np.array([np.mean([a for a, _ in v]) for v in per.values()])
    y = np.array([v[0][1] for v in per.values()])
    if y.sum() < 3 or (1 - y).sum() < 3:
        return float("nan"), int(y.sum()), int((1 - y).sum())
    return float(roc_auc_score(y, p)), int(y.sum()), int((1 - y).sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", default="/datasets/cache/nuscenes_front_trainval_v1")
    ap.add_argument("--dataroot", default="/datasets/nuscenes")
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--outdir", default="outputs/perception")
    ap.add_argument("--split", choices=("official", "day"), default="official")
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    root = Path(args.dataroot) / args.version
    logs = {l["token"]: l for l in json.loads((root / "log.json").read_text())}
    info = {s["name"]: {"wet": "rain" in s["description"].lower(), "night": "night" in s["description"].lower(),
                        "vehicle": logs[s["log_token"]]["vehicle"],
                        "day": logs[s["log_token"]]["vehicle"] + "_" + logs[s["log_token"]]["date_captured"]}
            for s in json.loads((root / "scene.json").read_text())}
    feat_file = outdir / f"wetness_features_stride{args.stride}.npz"

    if feat_file.exists():
        z = np.load(feat_file, allow_pickle=True)
        all_f, all_b, all_split, all_scene = z["feats"], z["bright"], list(z["split"]), list(z["scene"])
        print(f"loaded cached features from {feat_file}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        net.fc = torch.nn.Identity()
        net.eval().to(device)

        feats, bright, meta = {"train": [], "val": []}, {"train": [], "val": []}, {"train": [], "val": []}
        batch, batch_meta = [], []
        count = 0

        def flush():
            if not batch:
                return
            x = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).float().div(255)
            x = ((x - MEAN) / STD).to(device)
            with torch.no_grad():
                f = net(x).cpu().numpy()
            for fi, (split, bf, m) in zip(f, batch_meta):
                feats[split].append(fi)
                bright[split].append(bf)
                meta[split].append(m)
            batch.clear()
            batch_meta.clear()

        for shard in list_shards(Path(args.cache)):
            for rec in iter_shard(shard):
                split = rec.meta.get("split")
                if split not in ("train", "val"):
                    continue
                count += 1
                if count % args.stride:
                    continue
                scene = rec.meta["scene"]
                img = np.asarray(Image.open(io.BytesIO(rec.jpeg)).convert("RGB").resize((SIZE[1], SIZE[0])))
                batch.append(img)
                batch_meta.append((split, brightness_features(img), (scene, info[scene]["wet"], info[scene]["night"],
                                                                      info[scene]["vehicle"])))
                if len(batch) == 64:
                    flush()
            print(f"  {shard.name}: {len(meta['train'])} train / {len(meta['val'])} val frames")
        flush()
        all_f = np.array(feats["train"] + feats["val"])
        all_b = np.array(bright["train"] + bright["val"])
        all_split = ["train"] * len(meta["train"]) + ["val"] * len(meta["val"])
        all_scene = [m[0] for m in meta["train"]] + [m[0] for m in meta["val"]]
        np.savez_compressed(feat_file, feats=all_f, bright=all_b, split=np.array(all_split), scene=np.array(all_scene))

    scenes_arr = np.array(all_scene)
    y_all = np.array([info[sc]["wet"] for sc in all_scene], int)
    night_all = np.array([info[sc]["night"] for sc in all_scene])
    veh_all = np.array([info[sc]["vehicle"] for sc in all_scene])
    day_all = np.array([info[sc]["day"] for sc in all_scene])
    split_all = np.array(all_split)

    def model(c):
        return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000, class_weight="balanced"))

    if args.split == "official":
        tr, va = split_all == "train", split_all == "val"
        cnn, base = model(0.05).fit(all_f[tr], y_all[tr]), model(1.0).fit(all_b[tr], y_all[tr])
        p_cnn, p_base = cnn.predict_proba(all_f[va])[:, 1], base.predict_proba(all_b[va])[:, 1]
        ytr, yva, sva, nva, vva = y_all[tr], y_all[va], list(scenes_arr[va]), night_all[va], veh_all[va]
    else:  # out-of-fold predictions, folds grouped by vehicle + recording day
        p_cnn, p_base = np.zeros(len(y_all)), np.zeros(len(y_all))
        wet_days = sorted(set(day_all[y_all == 1]))
        print(f"5-fold cross-validation grouped by vehicle+day: {len(set(day_all))} recording days, "
              f"{len(wet_days)} with rain")
        for d in wet_days:
            sel = day_all == d
            print(f"  rainy day {d}: {len(set(scenes_arr[sel & (y_all == 1)]))} wet / "
                  f"{len(set(scenes_arr[sel & (y_all == 0)]))} dry scenes")
        folds = []
        print(f"\n  {'fold':<6}{'wet/dry scenes':>16}{'rainy days':>12}{'CNN AUROC':>11}{'brightness':>12}")
        for k, (tr_i, va_i) in enumerate(GroupKFold(n_splits=5).split(all_f, y_all, groups=day_all)):
            p_cnn[va_i] = model(0.05).fit(all_f[tr_i], y_all[tr_i]).predict_proba(all_f[va_i])[:, 1]
            p_base[va_i] = model(1.0).fit(all_b[tr_i], y_all[tr_i]).predict_proba(all_b[va_i])[:, 1]
            # within-fold AUROC: one model, one calibration (pooling folds mixes calibrations)
            a_c, nw, nd = scene_auc(p_cnn[va_i], y_all[va_i], list(scenes_arr[va_i]), None)
            a_b, _, _ = scene_auc(p_base[va_i], y_all[va_i], list(scenes_arr[va_i]), None)
            nwd = len(set(day_all[va_i][y_all[va_i] == 1]))
            folds.append({"cnn_auroc": a_c, "brightness_auroc": a_b, "wet_scenes": nw, "dry_scenes": nd,
                          "rainy_days": nwd})
            print(f"  {k:<6}{str(nw) + '/' + str(nd):>16}{nwd:>12}{a_c:>11.3f}{a_b:>12.3f}")
        ok_f = [f for f in folds if f["cnn_auroc"] == f["cnn_auroc"]]
        if ok_f:
            print(f"  mean over {len(ok_f)} folds with both classes: CNN {np.mean([f['cnn_auroc'] for f in ok_f]):.3f}, "
                  f"brightness {np.mean([f['brightness_auroc'] for f in ok_f]):.3f}")
        print("  (pooled numbers below mix five differently calibrated models; trust the per-fold table)")
        ytr, yva, sva, nva, vva = y_all, y_all, list(scenes_arr), night_all, veh_all

    res = {"split": args.split, "train_frames": int(len(ytr)), "val_frames": int(len(yva)),
           "train_wet_frames": int(ytr.sum()), "val_wet_frames": int(yva.sum())}
    for name, mask in (("overall", None), ("n008", vva == "n008"), ("n015", vva == "n015"),
                       ("day", ~nva), ("night", nva)):
        a_c, nw, nd = scene_auc(p_cnn, yva, sva, mask)
        a_b, _, _ = scene_auc(p_base, yva, sva, mask)
        res[name] = {"cnn_auroc": a_c, "brightness_auroc": a_b, "wet_scenes": nw, "dry_scenes": nd}

    def ok(v, thr):
        return v == v and v >= thr

    go = {"overall": ok(res["overall"]["cnn_auroc"], 0.85),
          "within_vehicle": ok(res["n008"]["cnn_auroc"], 0.80),
          "beyond_brightness": ok(res["n008"]["cnn_auroc"] - res["n008"]["brightness_auroc"], 0.10),
          "day": ok(res["day"]["cnn_auroc"], 0.75) or res["day"]["cnn_auroc"] != res["day"]["cnn_auroc"],
          "night": ok(res["night"]["cnn_auroc"], 0.75) or res["night"]["cnn_auroc"] != res["night"]["cnn_auroc"]}
    res["go"] = go
    if args.split == "day":
        res["folds"] = folds
    res["overall_go"] = all(go.values())
    tag = "" if args.split == "official" else "_daysplit"
    (outdir / f"wetness_feasibility{tag}.json").write_text(json.dumps(res, indent=2))

    print(f"\nFrames: train {res['train_frames']} ({res['train_wet_frames']} wet), "
          f"val {res['val_frames']} ({res['val_wet_frames']} wet)")
    print(f"\n  {'subset':<9}{'wet/dry scenes':>16}{'CNN AUROC':>11}{'brightness':>12}")
    for name in ("overall", "n008", "n015", "day", "night"):
        r = res[name]
        print(f"  {name:<9}{str(r['wet_scenes']) + '/' + str(r['dry_scenes']):>16}"
              f"{r['cnn_auroc']:>11.3f}{r['brightness_auroc']:>12.3f}")
    print("\nCriteria: " + ", ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in go.items()))
    print(f"Overall: {'GO' if res['overall_go'] else 'NO-GO'}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for p, lab in ((p_cnn, "CNN linear probe"), (p_base, "brightness baseline")):
        fpr, tpr, _ = roc_curve(yva, p)
        axes[0].plot(fpr, tpr, label=f"{lab} (frame AUROC {roc_auc_score(yva, p):.2f})")
    axes[0].plot([0, 1], [0, 1], "k:", lw=0.8)
    axes[0].set(title=f"wet-road detection ({args.split} split)", xlabel="false positive rate", ylabel="true positive rate")
    axes[0].legend(fontsize=8)
    names = ["overall", "n008", "n015", "day", "night"]
    xs = np.arange(len(names))
    axes[1].bar(xs - 0.2, [res[n]["cnn_auroc"] for n in names], 0.4, label="CNN")
    axes[1].bar(xs + 0.2, [res[n]["brightness_auroc"] for n in names], 0.4, label="brightness")
    axes[1].axhline(0.5, color="k", lw=0.8, ls=":")
    axes[1].set_xticks(xs, names)
    axes[1].set(title="scene-level AUROC by subset (0.5 = guessing)", ylim=(0, 1))
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / f"wetness_feasibility{tag}.png", dpi=110)
    print(f"Saved {outdir}/wetness_feasibility{tag}.json and .png  (split: {args.split})")


if __name__ == "__main__":
    main()
