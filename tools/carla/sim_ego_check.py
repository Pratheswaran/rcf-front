#!/usr/bin/env python3
"""Analyse a closed-loop ego check recording (tools/carla/run_sim_ego_check.sh).

1. ego_motion node (/ego/twist) vs simulator truth (/vehicle/twist): speed and yaw-rate errors while moving.
2. CARLA radar velocity vs the value a static target would show given the true ego motion.
3. Height of road returns relative to the radar (mounted 0.50 m above base_link).
Writes outputs/carla/sim_ego_check.{json,png}.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

RADAR_X, RADAR_Y, RADAR_Z = 3.412, 0.0, 0.50


def sec(st):
    return st.sec + st.nanosec * 1e-9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag", default="outputs/carla/ego_check_bag")
    ap.add_argument("--out", default="outputs/carla/sim_ego_check.json")
    ap.add_argument("--dt", type=float, default=0.05, help="simulation tick (s)")
    ap.add_argument("--radar-tick", type=float, default=0.1, help="radar sensor_tick (s)")
    a = ap.parse_args()
    truth, ego, scans = [], [], []
    with AnyReader([Path(a.bag)], default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as r:
        for c, _, raw in r.messages():
            if c.topic not in ("/vehicle/twist", "/ego/twist", "/carla/ego/front_radar/point_cloud"):
                continue
            m = r.deserialize(raw, c.msgtype)
            t = sec(m.header.stamp)
            if c.topic == "/vehicle/twist":
                truth.append((t, m.twist.linear.x, m.twist.linear.y, m.twist.angular.z))
            elif c.topic == "/ego/twist":
                ego.append((t, m.twist.twist.linear.x, m.twist.twist.angular.z))
            else:
                n = m.width * m.height
                if n:
                    scans.append((t, np.frombuffer(bytes(m.data), np.float32).reshape(n, m.point_step // 4)[:, :4]))
    T, E = np.array(sorted(truth)), np.array(sorted(ego))
    res = {"truth_msgs": len(T), "ego_msgs": len(E), "radar_scans": len(scans)}
    if len(E) == 0:
        raise SystemExit(f"no /ego/twist messages (see outputs/carla/ego_node.log); {res}")
    v_true = np.interp(E[:, 0], T[:, 0], T[:, 1])
    w_true = np.interp(E[:, 0], T[:, 0], T[:, 3])
    moving = v_true > 1.0
    dv, dw = E[moving, 1] - v_true[moving], E[moving, 2] - w_true[moving]
    res["ego_motion"] = {
        "samples_moving": int(moving.sum()),
        "speed_rmse_mps": round(float(np.sqrt(np.mean(dv ** 2))), 4),
        "speed_bias_mps": round(float(np.mean(dv)), 4),
        "yaw_rate_rmse_deg_s": round(float(np.degrees(np.sqrt(np.mean(dw ** 2)))), 3),
        "yaw_rate_bias_deg_s": round(float(np.degrees(np.mean(dw))), 3)}

    # CARLA radar velocity = displacement since the last radar scan / ONE simulation tick (Radar.cpp),
    # i.e. radar_tick/dt times too large; the first scan after spawn compares against a pre-attach position
    vscale = a.dt / a.radar_tick
    meas, raw_meas, pred, heights = [], [], [], []
    for t, P in scans[1:]:
        vx = np.interp(t, T[:, 0], T[:, 1]); vy = np.interp(t, T[:, 0], T[:, 2]); wz = np.interp(t, T[:, 0], T[:, 3])
        vs = np.array([vx - wz * RADAR_Y, vy + wz * RADAR_X, 0.0])   # radar velocity in base_link
        rng = np.linalg.norm(P[:, :3], axis=1)
        u = P[:, :3] / np.maximum(rng[:, None], 1e-6)
        meas.append(P[:, 3] * vscale); raw_meas.append(P[:, 3]); pred.append(-(u @ vs))
        heights.append(P[:, 2] + RADAR_Z)
    meas, raw_meas, pred, h = (np.concatenate(x) for x in (meas, raw_meas, pred, heights))
    absurd = np.abs(raw_meas) > 100.0
    fast = (np.abs(pred) > 2.0) & ~absurd
    resid = meas - pred
    res["radar_velocity"] = {
        "detections": int(len(meas)),
        "velocity_scale_applied": vscale,
        "raw_ratio_median": round(float(np.median(raw_meas[fast] / pred[fast])), 3),
        "ratio_measured_to_static_prediction_median": round(float(np.median(meas[fast] / pred[fast])), 3),
        "absurd_over_100mps_after_first_scan": int(absurd.sum()),
        "residual_median_mps": round(float(np.median(resid)), 3),
        "share_within_0p5_mps_pct": round(float(100 * np.mean(np.abs(resid) < 0.5)), 1)}
    low = h[h < 0.3]
    res["road_returns"] = {
        "share_below_0p3m_pct": round(float(100 * np.mean(h < 0.3)), 1),
        "height_above_base_link_m_p10_p50_p90": [round(float(np.percentile(low, q)), 3) for q in (10, 50, 90)]
        if len(low) else None}

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t0 = T[0, 0]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(T[:, 0] - t0, T[:, 1], color="#888", lw=2.5, label="simulator truth")
    ax[0].plot(E[:, 0] - t0, E[:, 1], color="#2a6fdb", lw=1, label="ego_motion node")
    ax[0].set(xlabel="sim time (s)", ylabel="speed (m/s)",
              title=f"speed: RMSE {res['ego_motion']['speed_rmse_mps']} m/s")
    ax[1].plot(T[:, 0] - t0, np.degrees(T[:, 3]), color="#888", lw=2.5, label="simulator truth")
    ax[1].plot(E[:, 0] - t0, np.degrees(E[:, 2]), color="#2a6fdb", lw=1, label="ego_motion node")
    ax[1].set(xlabel="sim time (s)", ylabel="yaw rate (deg/s)",
              title=f"yaw rate: RMSE {res['ego_motion']['yaw_rate_rmse_deg_s']} deg/s")
    ax[2].scatter(pred, meas, s=2, alpha=0.3, color="#2a6fdb")
    lim = [min(pred.min(), meas.min()) - 1, max(pred.max(), meas.max()) + 1]
    ax[2].plot(lim, lim, color="#c0392b", lw=1, ls="--", label="static target (measured = predicted)")
    ax[2].set(xlabel="predicted radial velocity of a static target (m/s)", ylabel="CARLA radar velocity (m/s)",
              title=f"radar velocity: median ratio {res['radar_velocity']['ratio_measured_to_static_prediction_median']}")
    for x in ax:
        x.legend(fontsize=8, frameon=False)
        for s in ("top", "right"):
            x.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=140)
    print(f"saved {out} and {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
