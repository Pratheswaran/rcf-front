"""Calibrated uncertainty for a trained detector: split-conformal position/velocity intervals + score calibration.

1. Runs the model on every validation keyframe (or loads cached predictions).
2. Splits validation into a CALIBRATION half and a TEST half by recording (log), so that scenes recorded
   together never end up on both sides.
3. On the calibration half, per class and range bin (0-15, 15-30, 30-50 m):
   * position radius r: the conformal quantile of the centre error of matched detections (within 4 m),
     so that the true centre lies within r of the prediction with >= 90 % probability
   * velocity radius: the same for the velocity-vector error
   * score calibration: isotonic map raw score -> P(real object within 2 m)
4. On the TEST half, checks the promise: empirical coverage of each interval (target >= 90 %) and the
   expected calibration error (ECE) of raw vs calibrated scores.
Writes outputs/conformal/{conformal.json, conformal.png} and the deployable table
perception/rcf/uncertainty/conformal_<tag>.json.

Example (inside the dev container, GPU, a few minutes):
    python tools/eval/conformal_calibration.py --checkpoint checkpoints/fusion_robust_ft/best.pt --tag runD
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "perception"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, IterableDataset, get_worker_info  # noqa: E402

from rcf.data.front_zone import CLASS_GROUPS, in_zone  # noqa: E402
from rcf.data.sample_cache import iter_shard, list_shards  # noqa: E402
from rcf.models.bev import BevGrid  # noqa: E402
from rcf.models.centerpoint_head import decode  # noqa: E402
from rcf.train.cache_dataset import collate, record_to_sample  # noqa: E402
from rcf.uncertainty import (RANGE_BINS, ConformalTable, conformal_quantile, expected_calibration_error,  # noqa: E402
                             isotonic_knots, range_bin)

MATCH_UNCERTAINTY_M = 4.0
MATCH_TP_M = 2.0


def _identity(x):
    return x


class ValFrames(IterableDataset):
    def __init__(self, cache, grid, use_image):
        self.shards, self.grid, self.use_image = list_shards(Path(cache)), grid, use_image

    def __iter__(self):
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        for si, shard in enumerate(self.shards):
            if si % nw != wid:
                continue
            for rec in iter_shard(shard, split="val"):
                yield rec.meta["scene"], record_to_sample(rec, self.grid, use_image=self.use_image)


def load_model(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    a = ckpt.get("args", {})
    kind = a.get("model", "radar" if "radar" in str(path) else "fusion")
    n = len(CLASS_GROUPS)
    if kind == "radar":
        from rcf.models.radar_baseline import RadarBaseline
        model = RadarBaseline(num_classes=n)
    elif kind == "fusion":
        from rcf.models.fusion import FusionBEV
        model = FusionBEV(num_classes=n, pretrained=False, gate=bool(a.get("gate", False)))
    else:
        from rcf.models.camera_lss import CameraLSS
        model = CameraLSS(num_classes=n, pretrained=False)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), kind


@torch.no_grad()
def run_inference(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, kind = load_model(args.checkpoint, device)
    loader = DataLoader(ValFrames(args.cache, model.grid, kind != "radar"), batch_size=args.batch,
                        collate_fn=_identity, num_workers=args.workers)
    scenes, preds, gts, labels = [], [], [], []
    for n, items in enumerate(loader, 1):
        samples = [s for _, s in items]
        b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in collate(samples).items()}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if kind == "radar":
                hm, reg = model(b["points"], b["point_mask"])
            elif kind == "fusion":
                hm, reg, _ = model(b["image"], b["cam_intrinsic"], b["ego_from_cam"], b["points"], b["point_mask"])
            else:
                hm, reg, _ = model(b["image"], b["cam_intrinsic"], b["ego_from_cam"])
        for (scene, s), p in zip(items, decode(hm, reg, model.grid)):
            scenes.append(scene)
            preds.append(np.asarray(p, np.float32))
            gts.append(s["gt_boxes"])
            labels.append(s["gt_labels"])
        if n % 50 == 0:
            print(f"  {len(scenes)} frames")
    return {"scenes": scenes, "preds": preds, "gts": gts, "labels": labels}


def match_frame(p, g, thr):
    """Greedy (by score) centre-distance matching of one class in one frame -> list of (pred idx, gt idx, dist)."""
    pairs, used = [], np.zeros(len(g), bool)
    for i in np.argsort(-p[:, 9]):
        if not len(g):
            break
        d = np.hypot(g[:, 0] - p[i, 0], g[:, 1] - p[i, 1])
        d[used] = np.inf
        j = int(np.argmin(d))
        if d[j] <= thr:
            used[j] = True
            pairs.append((int(i), j, float(d[j])))
    return pairs


def collect(data, frame_ids):
    """Per class: matched-pair errors (4 m) with range bins, and (score, is_tp@2m) for every in-zone detection."""
    out = {c: {"pos": [], "vel": [], "bin": [], "score": [], "tp": []} for c in CLASS_GROUPS}
    for f in frame_ids:
        P, G, L = data["preds"][f], data["gts"][f], data["labels"][f]
        for ci, name in enumerate(CLASS_GROUPS):
            p = P[P[:, 10] == ci] if len(P) else P
            g = G[L == ci] if len(G) else G
            if len(p):
                p = p[in_zone(p[:, 0], p[:, 1])]
            if len(g):
                g = g[in_zone(g[:, 0], g[:, 1])]
            if not len(p):
                continue
            for i, j, d in match_frame(p, g, MATCH_UNCERTAINTY_M):
                out[name]["pos"].append(d)
                out[name]["vel"].append(float(np.hypot(*(g[j, 7:9] - p[i, 7:9]))))
                out[name]["bin"].append(range_bin(float(np.hypot(g[j, 0], g[j, 1]))))
            tp = np.zeros(len(p), bool)
            for i, _, _ in match_frame(p, g, MATCH_TP_M):
                tp[i] = True
            out[name]["score"] += p[:, 9].tolist()
            out[name]["tp"] += tp.tolist()
    return {c: {k: np.array(v) for k, v in d.items()} for c, d in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", default="checkpoints/fusion_robust_ft/best.pt")
    ap.add_argument("--tag", default="runD")
    ap.add_argument("--cache", default="/datasets/cache/nuscenes_front_trainval_v1")
    ap.add_argument("--dataroot", default="/datasets/nuscenes")
    ap.add_argument("--version", default="v1.0-trainval")
    ap.add_argument("--alpha", type=float, default=0.10, help="miscoverage: 0.10 -> 90 % intervals")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="outputs/conformal")
    ap.add_argument("--no-write", action="store_true", help="do not write the table into perception/")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cached = out / f"preds_{args.tag}.pkl"
    if cached.exists():
        data = pickle.loads(cached.read_bytes())
        print(f"loaded cached predictions {cached} ({len(data['scenes'])} frames)")
    else:
        data = run_inference(args)
        cached.write_bytes(pickle.dumps(data))
        print(f"{len(data['scenes'])} validation frames; predictions cached in {cached}")

    # split by recording (log): alternate sorted logs between calibration and test
    root = Path(args.dataroot) / args.version
    scene_log = {s["name"]: s["log_token"] for s in json.loads((root / "scene.json").read_text())}
    logs = sorted({scene_log.get(s, s) for s in data["scenes"]})
    calib_logs = set(logs[0::2])
    calib = [i for i, s in enumerate(data["scenes"]) if scene_log.get(s, s) in calib_logs]
    test = [i for i, s in enumerate(data["scenes"]) if scene_log.get(s, s) not in calib_logs]
    print(f"split by recording: {len(logs)} logs -> calibration {len(calib)} frames "
          f"({len(calib_logs)} logs), test {len(test)} frames ({len(logs) - len(calib_logs)} logs)")
    cal, tst = collect(data, calib), collect(data, test)

    nb = len(RANGE_BINS) - 1
    bin_names = [f"{RANGE_BINS[i]:.0f}-{RANGE_BINS[i + 1]:.0f} m" for i in range(nb)]
    position, velocity, knots, report = {}, {}, {}, {"alpha": args.alpha, "classes": {}}
    print(f"\n{1 - args.alpha:.0%} intervals (calibrated on calibration half, checked on test half)")
    print(f"  {'class':<11}{'range':>10}{'n cal':>7}{'pos r (m)':>11}{'covered':>9}"
          f"{'vel r (m/s)':>13}{'covered':>9}{'n test':>8}")
    for name in CLASS_GROUPS:
        c, t = cal[name], tst[name]
        position[name], velocity[name] = [], []
        rows = []
        for b in range(nb):
            mc, mt = c["bin"] == b, t["bin"] == b
            rp = conformal_quantile(c["pos"][mc], args.alpha)
            rv = conformal_quantile(c["vel"][mc], args.alpha)
            cov_p = float((t["pos"][mt] <= rp).mean()) if mt.any() else float("nan")
            cov_v = float((t["vel"][mt] <= rv).mean()) if mt.any() else float("nan")
            position[name].append(rp)
            velocity[name].append(rv)
            rows.append({"range": bin_names[b], "n_cal": int(mc.sum()), "n_test": int(mt.sum()),
                         "position_radius_m": rp, "position_coverage": cov_p,
                         "velocity_radius_mps": rv, "velocity_coverage": cov_v})
            print(f"  {name:<11}{bin_names[b]:>10}{int(mc.sum()):>7}{rp:>11.2f}{cov_p:>9.1%}"
                  f"{rv:>13.2f}{cov_v:>9.1%}{int(mt.sum()):>8}")
        # score calibration
        if len(c["score"]) >= 10:
            x, y = isotonic_knots(c["score"], c["tp"].astype(float))
        else:   # too few detections to calibrate: identity map
            x, y = [0.0, 1.0], [0.0, 1.0]
        knots[name] = [x, y]
        cal_prob = np.interp(t["score"], x, y)
        has_t = len(t["score"]) > 0
        ece_raw = expected_calibration_error(t["score"], t["tp"].astype(float)) if has_t else float("nan")
        ece_cal = expected_calibration_error(cal_prob, t["tp"].astype(float)) if has_t else float("nan")
        report["classes"][name] = {"bins": rows, "ece_raw": ece_raw, "ece_calibrated": ece_cal,
                                   "detections_test": int(len(t["score"]))}

    print("\nScore calibration on the test half (expected calibration error, lower is better)")
    for name in CLASS_GROUPS:
        r = report["classes"][name]
        print(f"  {name:<11} raw score ECE {r['ece_raw']:.3f}  ->  calibrated {r['ece_calibrated']:.3f}"
              f"  ({r['detections_test']} detections)")
    covs = [b[k] for r in report["classes"].values() for b in r["bins"]
            for k in ("position_coverage", "velocity_coverage") if b["n_test"] >= 30 and b["n_cal"] >= 30]
    report["min_coverage_cells_ge30"] = float(min(covs)) if covs else float("nan")
    report["mean_coverage_cells_ge30"] = float(np.mean(covs)) if covs else float("nan")
    print(f"\nCoverage over cells with >= 30 samples on both halves: mean {report['mean_coverage_cells_ge30']:.1%}, "
          f"min {report['min_coverage_cells_ge30']:.1%} (target {1 - args.alpha:.0%})")
    (out / "conformal.json").write_text(json.dumps(report, indent=2))

    table = ConformalTable(args.alpha, list(RANGE_BINS), position, velocity, knots,
                           {"checkpoint": args.checkpoint, "calibration_frames": len(calib),
                            "match_uncertainty_m": MATCH_UNCERTAINTY_M, "match_tp_m": MATCH_TP_M,
                            "note": "intervals hold for detections that match a real object within 4 m"})
    if not args.no_write:
        dest = Path(__file__).resolve().parents[2] / "perception" / "rcf" / "uncertainty" / f"conformal_{args.tag}.json"
        table.save(dest)
        print(f"Wrote deployable table {dest}")

    # figure: position radius per class/range + reliability diagram
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    w = 0.2
    for k, name in enumerate(CLASS_GROUPS):
        r = [min(v, 4.0) for v in position[name]]
        axes[0].bar(np.arange(nb) + (k - 1.5) * w, r, w, label=name)
    axes[0].set_xticks(range(nb), bin_names)
    axes[0].set(ylabel="90 % position radius (m)", title="Where is the object really? (matched detections)")
    axes[0].legend(fontsize=8)
    edges = np.linspace(0, 1, 11)
    for name in CLASS_GROUPS:
        t = tst[name]
        if not len(t["score"]):
            continue
        prob = np.interp(t["score"], *knots[name])
        for vals, ls in ((t["score"], ":"), (prob, "-")):
            idx = np.clip(np.digitize(vals, edges) - 1, 0, 9)
            xs = [vals[idx == b].mean() for b in range(10) if (idx == b).sum() >= 20]
            ys = [t["tp"][idx == b].mean() for b in range(10) if (idx == b).sum() >= 20]
            axes[1].plot(xs, ys, ls, marker="o", ms=3, label=f"{name} {'raw' if ls == ':' else 'calibrated'}")
    axes[1].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[1].set(xlabel="score", ylabel="fraction that are real objects", title="Score reliability (test half)",
                xlim=(0, 1), ylim=(0, 1))
    axes[1].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "conformal.png", dpi=110)
    print(f"Saved {out}/conformal.json and .png")


if __name__ == "__main__":
    main()
