#!/usr/bin/env python3
"""Reference values from the real nuScenes front sensors, used to set up the CARLA adapter (ADR-0016).

Reads every RADAR_FRONT sweep with the same loader as the MCAP export (RadarPointCloud default filters):
RCS distribution, dyn_prop classes with their compensated speeds, detections per scan, and the
CAM_FRONT / RADAR_FRONT mounting and intrinsics. Writes outputs/carla/nuscenes_reference.{json,png}.

Example (dev container): python tools/carla/nuscenes_sensor_reference.py
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import RadarPointCloud
from pyquaternion import Quaternion

DYN = {0: "moving", 1: "stationary", 2: "oncoming", 3: "stationary candidate",
       4: "unknown", 5: "crossing stationary", 6: "crossing moving", 7: "stopped"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--root", default="/datasets/nuscenes")
    ap.add_argument("--out", default="outputs/carla/nuscenes_reference.json")
    a = ap.parse_args()
    nusc = NuScenes(a.version, a.root, verbose=False)
    root = Path(a.root)

    rcs, dyn, vcomp, depth, npts = [], [], [], [], []
    mounts = {}
    for sd in nusc.sample_data:
        ch = sd["channel"]
        if ch in ("CAM_FRONT", "RADAR_FRONT") and ch not in mounts:
            cal = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
            yaw, pitch, roll = (np.degrees(x) for x in Quaternion(cal["rotation"]).yaw_pitch_roll)
            mounts[ch] = {"translation_m": [round(x, 3) for x in cal["translation"]],
                          "yaw_pitch_roll_deg": [round(yaw, 2), round(pitch, 2), round(roll, 2)]}
            if cal["camera_intrinsic"]:
                k = np.array(cal["camera_intrinsic"])
                mounts[ch]["fx_fy_cx_cy"] = [round(k[0, 0], 1), round(k[1, 1], 1),
                                             round(k[0, 2], 1), round(k[1, 2], 1)]
                mounts[ch]["horizontal_fov_deg"] = round(float(np.degrees(2 * np.arctan(800 / k[0, 0]))), 2)
        if ch != "RADAR_FRONT":
            continue
        p = RadarPointCloud.from_file(str(root / sd["filename"])).points.T  # x y z dyn_prop id rcs vx vy vx_comp vy_comp ...
        npts.append(len(p))
        if len(p):
            rcs.append(p[:, 5]); dyn.append(p[:, 3].astype(int))
            vcomp.append(np.hypot(p[:, 8], p[:, 9])); depth.append(np.hypot(p[:, 0], p[:, 1]))
    rcs, dyn, vcomp, depth = (np.concatenate(x) for x in (rcs, dyn, vcomp, depth))

    res = {"version": a.version, "radar_scans": len(npts), "detections": int(len(rcs)),
           "detections_per_scan_median": float(np.median(npts)),
           "rcs_dbsm": {q: float(np.percentile(rcs, int(q[1:]))) for q in ("p10", "p25", "p50", "p75", "p90")},
           "range_m_median": float(np.median(depth)), "mounts": mounts, "dyn_prop": {}}
    for c, n in sorted(Counter(dyn.tolist()).items()):
        v = vcomp[dyn == c]
        res["dyn_prop"][f"{c} {DYN.get(c, '?')}"] = {
            "share_pct": round(100 * n / len(dyn), 1),
            "speed_mps_p50": round(float(np.median(v)), 2), "speed_mps_p90": round(float(np.percentile(v, 90)), 2)}

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.hist(rcs, bins=np.arange(-20, 45, 1), color="#2a6fdb")
    a1.axvline(res["rcs_dbsm"]["p50"], color="#c0392b", ls="--", lw=1.5)
    a1.text(res["rcs_dbsm"]["p50"] + 1, a1.get_ylim()[1] * 0.92, f"median {res['rcs_dbsm']['p50']:.1f} dBsm",
            color="#c0392b", fontsize=9)
    a1.set_xlabel("RCS (dBsm)"); a1.set_ylabel("detections")
    a1.set_title("nuScenes RADAR_FRONT reflection strength", fontsize=10)
    names = list(res["dyn_prop"]); shares = [res["dyn_prop"][k]["share_pct"] for k in names]
    bars = a2.barh(names, shares, color="#2a6fdb")
    for b, k in zip(bars, names):
        d = res["dyn_prop"][k]
        a2.text(b.get_width() + 0.5, b.get_y() + b.get_height() / 2,
                f"{d['share_pct']}%  (speed p50 {d['speed_mps_p50']} m/s)", va="center", fontsize=8)
    a2.invert_yaxis(); a2.set_xlim(0, max(shares) * 1.6); a2.set_xlabel("share of detections (%)")
    a2.set_title("dyn_prop classes and their compensated speed", fontsize=10)
    for ax in (a1, a2):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle(f"Reference for the CARLA radar adapter ({a.version}, {res['radar_scans']} scans, "
                 f"{res['detections']} detections)", fontsize=11)
    fig.tight_layout(); fig.savefig(out.with_suffix(".png"), dpi=150)
    print(f"saved {out} and {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
