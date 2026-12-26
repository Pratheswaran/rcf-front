"""Front-zone BEV detection metrics, nuScenes-style but custom (NOT comparable to the leaderboard).

- Zone: 0-50 m, +/-32 deg (the ODD perception zone); GT boxes without any lidar/radar point are ignored.
- Matching: greedy by score, centre distance in BEV, thresholds 0.5 / 1 / 2 / 4 m, per class.
- AP: precision interpolated at 101 recall points, nuScenes convention (min recall 0.1, min precision 0.1).
- Errors at the 2 m threshold for true positives: translation (m) and velocity (m/s).
- VRU recall at <= 0.1 false positives per frame (REQ_SYS_010): pedestrians + cyclists, 2 m threshold.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from rcf.data.front_zone import CLASS_GROUPS, in_zone

THRESHOLDS = (0.5, 1.0, 2.0, 4.0)
VRU = ("pedestrian", "cyclist")


def _match(preds: List[np.ndarray], gts: List[np.ndarray], thr: float):
    """preds/gts: per frame arrays (P, 11) and (G, 9) of one class. Returns sorted scores, tp flags, errors."""
    entries = [(p[9], f, i) for f, pf in enumerate(preds) for i, p in enumerate(pf)]
    entries.sort(key=lambda e: -e[0])
    used = [np.zeros(len(g), bool) for g in gts]
    scores, tp, trans, vel = [], [], [], []
    for score, f, i in entries:
        p, g = preds[f][i], gts[f]
        best, best_d = -1, thr
        if len(g):
            d = np.hypot(g[:, 0] - p[0], g[:, 1] - p[1])
            d[used[f]] = np.inf
            j = int(np.argmin(d))
            if d[j] <= thr:
                best, best_d = j, d[j]
        scores.append(score)
        tp.append(best >= 0)
        if best >= 0:
            used[f][best] = True
            trans.append(best_d)
            vel.append(float(np.hypot(*(g[best, 7:9] - p[7:9]))))
    return np.array(scores), np.array(tp, bool), trans, vel


def average_precision(tp: np.ndarray, n_gt: int, min_recall: float = 0.1, min_precision: float = 0.1) -> float:
    if n_gt == 0:
        return float("nan")
    if len(tp) == 0:
        return 0.0
    ctp = np.cumsum(tp)
    precision = ctp / np.arange(1, len(tp) + 1)
    recall = ctp / n_gt
    rec_pts = np.linspace(0, 1, 101)
    prec_interp = np.interp(rec_pts, recall, precision, right=0)
    prec_interp = prec_interp[round(100 * min_recall) + 1:]
    prec_interp -= min_precision
    prec_interp[prec_interp < 0] = 0
    return float(np.mean(prec_interp)) / (1.0 - min_precision)


def filter_zone(arr: np.ndarray) -> np.ndarray:
    return arr[in_zone(arr[:, 0], arr[:, 1])] if len(arr) else arr


def evaluate(pred_list: List[np.ndarray], gt_boxes: List[np.ndarray], gt_labels: List[np.ndarray]) -> Dict:
    """pred_list: per frame (P, 11) x y z w l h yaw vx vy score label; gt: per frame boxes (G, 9) + labels (G,)."""
    frames = len(pred_list)
    res = {"frames": frames, "per_class": {}}
    aps = []
    for c, name in enumerate(CLASS_GROUPS):
        preds = [filter_zone(p[p[:, 10] == c]) for p in pred_list]
        gts = [filter_zone(g[l == c]) for g, l in zip(gt_boxes, gt_labels)]
        n_gt = int(sum(len(g) for g in gts))
        cls = {"gt": n_gt, "ap": {}}
        for thr in THRESHOLDS:
            _, tp, trans, vel = _match(preds, gts, thr)
            cls["ap"][str(thr)] = average_precision(tp, n_gt)
            if thr == 2.0:
                cls["ate_m"] = float(np.mean(trans)) if trans else float("nan")
                cls["ave_mps"] = float(np.mean(vel)) if vel else float("nan")
        cls["map"] = float(np.nanmean(list(cls["ap"].values()))) if n_gt else float("nan")
        res["per_class"][name] = cls
        if n_gt:
            aps.append(cls["map"])
    res["mAP"] = float(np.mean(aps)) if aps else float("nan")
    res["vru_recall_at_0.1fp"] = vru_recall_at_fp(pred_list, gt_boxes, gt_labels)
    return res


def vru_recall_at_fp(pred_list, gt_boxes, gt_labels, max_fp_per_frame: float = 0.1, thr: float = 2.0) -> float:
    frames = len(pred_list)
    all_scores, all_tp, n_gt = [], [], 0
    for name in VRU:
        c = CLASS_GROUPS.index(name)
        preds = [filter_zone(p[p[:, 10] == c]) for p in pred_list]
        gts = [filter_zone(g[l == c]) for g, l in zip(gt_boxes, gt_labels)]
        n_gt += int(sum(len(g) for g in gts))
        s, tp, _, _ = _match(preds, gts, thr)
        all_scores.append(s)
        all_tp.append(tp)
    if n_gt == 0:
        return float("nan")
    s, tp = np.concatenate(all_scores), np.concatenate(all_tp)
    order = np.argsort(-s)
    tp = tp[order]
    fp_per_frame = np.cumsum(~tp) / max(frames, 1)
    recall = np.cumsum(tp) / n_gt
    ok = fp_per_frame <= max_fp_per_frame
    return float(recall[ok].max()) if ok.any() else 0.0
