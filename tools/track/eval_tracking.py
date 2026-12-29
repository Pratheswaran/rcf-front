"""Evaluate the tracker prototype on the validation sequences (Week 10).

Detections (score >= --score) are moved into the scene's odometry frame with the dead-reckoned ego pose
(as the C++ chain will do), tracked, and the confirmed tracks are moved back to base_link and compared with
the ground truth of the same keyframe (valid boxes in the front zone), class by class, Hungarian matching
on centre distance <= 2 m (the widest centre-distance threshold of the detection metric).

Reported, tracks vs the per-frame detections they come from:
  MOTA = 1 - (FN + FP + IDSW) / GT  (tracks);  MODA = 1 - (FN + FP) / GT  (detections, no identity)
  IDSW: a ground-truth object matched to a different track than at its previous match
  velocity error |v - v_gt| and position error of matched objects (median, mean)
Scene halves: --scenes A or B selects a fixed half of the validation scenes (by a hash of the scene name).
Diagnose and choose settings on half A only; report the chosen setting once on half B (held out).
--variants runs named diagnostic settings side by side (see VARIANTS).
Writes docs/04_verification/reports/data/tracking.json (or tracking_<scenes>.json).

Example (inside the dev container):
    python tools/track/eval_tracking.py
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "perception"))

from rcf.data.front_zone import in_zone  # noqa: E402
from rcf.track import CLASSES, Det, Track, Tracker, TrackerParams  # noqa: E402
from rcf.track.ukf import UKF  # noqa: E402

MATCH_M = 2.0

# diagnostic settings: (tracker parameter overrides, measurement-variance scale, coast frames)
VARIANTS = {
    "default": ({}, 1.0, 1),
    "no_confirm_delay": ({"confirm_hits": 1}, 1.0, 1),
    "meas_noise_x0.25": ({}, 0.25, 1),
    "meas_noise_x0.1": ({}, 0.1, 1),
    "process_x0.5": ({"_q_scale": 0.5}, 1.0, 1),
    "process_x2": ({"_q_scale": 2.0}, 1.0, 1),
    "no_coast": ({}, 1.0, 0),
    "map_poses": ({"_poses": "map"}, 1.0, 1),        # dataset map poses instead of dead-reckoned odometry
    "no_coast_map_poses": ({"_poses": "map"}, 1.0, 0),
    "robust_noise": ({"_noise": "robust"}, 1.0, 1),   # measurement noise fitted on TRAIN (fit_measurement_noise.py)
    "robust_noise_no_coast": ({"_noise": "robust"}, 1.0, 0),
}
ROBUST_NOISE = ROOT / "perception/rcf/track/meas_noise_runD.json"


def robust_vars(row, table):
    """Position / velocity variance of a detection from the robust noise table (class, range bin)."""
    c = CLASSES[int(row[10])]
    rb = min(int(np.searchsorted(table["range_bins"], np.hypot(row[0], row[1]), side="right")) - 1,
             len(table["range_bins"]) - 2)
    ps = table["position_sd"][c][rb] or max(x for x in table["position_sd"][c] if x)
    vs = table["velocity_sd"][c][rb] or max(x for x in table["velocity_sd"][c] if x)
    return ps ** 2, vs ** 2


def make_params(over):
    p = TrackerParams()
    q = over.get("_q_scale", 1.0)
    p.sigma_a = {k: v * q for k, v in p.sigma_a.items()}
    p.sigma_w = {k: v * q for k, v in p.sigma_w.items()}
    for k, v in over.items():
        if not k.startswith("_"):
            setattr(p, k, v)
    return p


def scene_half(name: str) -> str:
    import hashlib
    return "A" if int(hashlib.sha256(name.encode()).hexdigest(), 16) % 2 == 0 else "B"


def match(pred_xy, gt_xy):
    if len(pred_xy) == 0 or len(gt_xy) == 0:
        return []
    cost = np.linalg.norm(pred_xy[:, None, :] - gt_xy[None, :, :], axis=2)
    r, c = linear_sum_assignment(cost)
    return [(i, j) for i, j in zip(r, c) if cost[i, j] <= MATCH_M]


class Acc:
    def __init__(self):
        self.gt = self.tp = self.fp = self.fn = self.idsw = 0
        self.vel, self.pos = [], []
        self.pair_trk, self.pair_det, self.shift = [], [], []   # tracks updated this frame: own detection vs track

    def summary(self, with_ids):
        v, p = np.asarray(self.vel), np.asarray(self.pos)
        out = {"gt": self.gt, "tp": self.tp, "fp": self.fp, "fn": self.fn,
               "vel_err_median": float(np.median(v)) if len(v) else None, "vel_err_mean": float(v.mean()) if len(v) else None,
               "pos_err_median": float(np.median(p)) if len(p) else None}
        if self.pair_trk:
            out["own_det_err_median"] = float(np.median(self.pair_det))
            out["own_trk_err_median"] = float(np.median(self.pair_trk))
            out["shift_from_own_det_median"] = float(np.median(self.shift))
            out["shift_from_own_det_p95"] = float(np.percentile(self.shift, 95))
        if with_ids:
            out["idsw"] = self.idsw
            out["mota"] = 1 - (self.fn + self.fp + self.idsw) / self.gt if self.gt else None
        else:
            out["moda"] = 1 - (self.fn + self.fp) / self.gt if self.gt else None
        return out


def run(data, params, score, coast=1, meas_scale=1.0, scenes="all", poses="odom", noise="conformal"):
    table = json.loads(ROBUST_NOISE.read_text()) if noise == "robust" else None
    trk_acc = {c: Acc() for c in range(len(CLASSES))}
    det_acc = {c: Acc() for c in range(len(CLASSES))}
    fallback, t_track = 0, 0.0
    n_frames = 0
    for scene, frames in data["scenes"].items():
        if scenes != "all" and scene_half(scene) != scenes:
            continue
        n_frames += len(frames)
        tracker = Tracker(params)
        last_match = {}                       # gt instance -> track id
        for f in frames:
            T = f["pose_map"] if poses == "map" else f["pose_odom"]
            if T is None:
                T, fallback = f["pose_map"], fallback + 1
            R, tvec = T[:2, :2], T[:2, 3]
            d = f["dets"]
            keep = d[:, 9] >= score if len(d) else np.zeros(0, bool)
            dets = []
            for row, pv, vv in zip(d[keep], f["pos_var"][keep], f["vel_var"][keep]):
                if table is not None:
                    pv, vv = robust_vars(row, table)
                p = R @ row[:2] + tvec
                v = R @ row[7:9]
                yaw = float(row[6] + np.arctan2(R[1, 0], R[0, 0]))
                dets.append(Det(p[0], p[1], v[0], v[1], int(row[10]), float(row[9]), float(pv) * meas_scale, float(vv) * meas_scale,
                                (float(row[4]), float(row[3]), float(row[5])), yaw))
            t0 = time.perf_counter()
            tracks = tracker.step(f["t_us"] * 1e-6, dets)
            t_track += time.perf_counter() - t0
            # output: confirmed tracks, also coasting through up to `coast` missed frames (bridges detector misses)
            conf = [tr for tr in tracks if tr.confirmed and tr.misses <= coast]

            g, lab = f["gt_boxes"], f["gt_labels"]
            ok = f["gt_valid"] & in_zone(g[:, 0], g[:, 1]) if len(g) else np.zeros(0, bool)
            for c in range(len(CLASSES)):
                gi = np.where(ok & (lab == c))[0]
                gxy, gv = g[gi, :2], g[gi, 7:9]
                # tracks, back to base_link
                tc = [tr for tr in conf if tr.cls == c]
                txy = np.array([R.T @ (tr.position - tvec) for tr in tc]).reshape(-1, 2)
                tv = np.array([R.T @ tr.velocity for tr in tc]).reshape(-1, 2)
                inz = in_zone(txy[:, 0], txy[:, 1]) if len(txy) else np.zeros(0, bool)
                tc, txy, tv = [t for t, k in zip(tc, inz) if k], txy[inz], tv[inz]
                a = trk_acc[c]
                m = match(txy, gxy)
                a.gt += len(gi)
                a.tp += len(m)
                a.fp += len(txy) - len(m)
                a.fn += len(gi) - len(m)
                for i, j in m:
                    a.vel.append(float(np.linalg.norm(tv[i] - gv[j])))
                    a.pos.append(float(np.linalg.norm(txy[i] - gxy[j])))
                    if tc[i].misses == 0:          # updated in this frame: compare with its own detection
                        own = R.T @ (tc[i].last_meas - tvec)
                        a.pair_trk.append(float(np.linalg.norm(txy[i] - gxy[j])))
                        a.pair_det.append(float(np.linalg.norm(own - gxy[j])))
                        a.shift.append(float(np.linalg.norm(txy[i] - own)))
                    inst = f["gt_instance"][gi[j]]
                    if inst is not None:
                        if inst in last_match and last_match[inst] != tc[i].id:
                            a.idsw += 1
                        last_match[inst] = tc[i].id
                # detections of the same frame (no identity)
                dc = d[keep & (d[:, 10] == c)] if len(d) else np.zeros((0, 11))
                dc = dc[in_zone(dc[:, 0], dc[:, 1])] if len(dc) else dc
                b = det_acc[c]
                m2 = match(dc[:, :2], gxy)
                b.gt += len(gi)
                b.tp += len(m2)
                b.fp += len(dc) - len(m2)
                b.fn += len(gi) - len(m2)
                for i, j in m2:
                    b.vel.append(float(np.linalg.norm(dc[i, 7:9] - gv[j])))
                    b.pos.append(float(np.linalg.norm(dc[i, :2] - gxy[j])))
    return trk_acc, det_acc, fallback, 1e3 * t_track / max(n_frames, 1), n_frames


def total(accs):
    t = Acc()
    for a in accs.values():
        t.gt += a.gt; t.tp += a.tp; t.fp += a.fp; t.fn += a.fn; t.idsw += a.idsw
        t.vel += a.vel; t.pos += a.pos
        t.pair_trk += a.pair_trk; t.pair_det += a.pair_det; t.shift += a.shift
    return t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="checkpoints/track/val_sequences.pkl")
    ap.add_argument("--score", type=float, default=0.3)
    ap.add_argument("--scenes", choices=("all", "A", "B"), default="all")
    ap.add_argument("--variants", default="default", help="comma-separated names from VARIANTS")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    with open(args.data, "rb") as f:
        data = pickle.load(f)
    res = {"scenes_half": args.scenes, "score": args.score, "match_m": MATCH_M, "variants": {}}
    print(f"tracking on validation scenes '{args.scenes}' (2 Hz keyframes), detections >= {args.score}, match <= {MATCH_M} m")
    det_done = False
    for name in args.variants.split(","):
        over, meas, coast = VARIANTS[name]
        Track._next_id = 1
        UKF.total_repairs = 0
        trk, det, fallback, ms, n = run(data, make_params(over), args.score, coast, meas, args.scenes,
                                        over.get("_poses", "odom"), over.get("_noise", "conformal"))
        v = {"frames": n, "odometry_fallback_frames": fallback, "tracker_ms_per_frame_python": ms,
             "ukf_covariance_repairs": UKF.total_repairs,
             "tracks": {CLASSES[c]: trk[c].summary(True) for c in trk}}
        v["tracks"]["all"] = total(trk).summary(True)
        res["variants"][name] = v
        if not det_done:
            res["detections"] = {CLASSES[c]: det[c].summary(False) for c in det}
            res["detections"]["all"] = total(det).summary(False)
            d = res["detections"]["all"]
            print(f"  {'detections (no tracking)':<26} frames {n:>5}  MODA {d['moda']:.3f}  FP {d['fp']:>6}  FN {d['fn']:>6}  "
                  f"vel med {d['vel_err_median']:.3f}  pos med {d['pos_err_median']:.3f}")
            det_done = True
        t = v["tracks"]["all"]
        per = " ".join(f"{c[:4]} {v['tracks'][c]['mota']:.3f}" for c in CLASSES if v["tracks"][c]["gt"])
        if "own_det_err_median" in t:
            print(f"  {'':<26} same objects, tracks updated this frame: own detection err {t['own_det_err_median']:.3f} m, "
                  f"track err {t['own_trk_err_median']:.3f} m; track moved from its detection: median "
                  f"{t['shift_from_own_det_median']:.3f} m, p95 {t['shift_from_own_det_p95']:.3f} m")
        print(f"  {name:<26} frames {n:>5}  MOTA {t['mota']:.3f}  FP {t['fp']:>6}  FN {t['fn']:>6}  IDSW {t['idsw']:>4}  "
              f"vel med {t['vel_err_median']:.3f}  pos med {t['pos_err_median']:.3f}  repairs {UKF.total_repairs:>3}  | {per}")
    out = Path(args.out or f"docs/04_verification/reports/data/tracking{'' if args.scenes == 'all' else '_' + args.scenes}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
