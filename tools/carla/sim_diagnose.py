#!/usr/bin/env python3
"""Diagnose a closed-loop ego check recording: radar velocity factor and absurd values by ego speed,
steering signal vs ego_motion yaw-rate spikes. Writes outputs/carla/sim_diagnose.{json,png}."""
import argparse
import json
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore

RADAR_X = 3.412


def sec(st):
    return st.sec + st.nanosec * 1e-9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag", default="outputs/carla/ego_check_bag")
    ap.add_argument("--out", default="outputs/carla/sim_diagnose.json")
    ap.add_argument("--absurd", type=float, default=100.0, help="|velocity| above this (m/s) counts as absurd")
    a = ap.parse_args()
    T, E, S, scans = [], [], [], []
    with AnyReader([Path(a.bag)], default_typestore=get_typestore(Stores.ROS2_HUMBLE)) as r:
        for c, _, raw in r.messages():
            if c.topic not in ("/vehicle/twist", "/ego/twist", "/vehicle/steering", "/carla/ego/front_radar/point_cloud"):
                continue
            m = r.deserialize(raw, c.msgtype)
            t = sec(m.header.stamp)
            if c.topic == "/vehicle/twist":
                T.append((t, m.twist.linear.x, m.twist.linear.y, m.twist.angular.z))
            elif c.topic == "/ego/twist":
                E.append((t, m.twist.twist.angular.z))
            elif c.topic == "/vehicle/steering":
                S.append((t, m.position[0]))
            else:
                n = m.width * m.height
                if n:
                    scans.append((t, np.frombuffer(bytes(m.data), np.float32).reshape(n, m.point_step // 4)[:, :4]))
    T, E, S = (np.array(sorted(x)) for x in (T, E, S))
    t0 = T[0, 0]
    res = {}

    # 1. radar: factor by speed band, absurd values
    rows, absurd_t = [], []
    for t, P in scans:
        vx = np.interp(t, T[:, 0], T[:, 1]); vy = np.interp(t, T[:, 0], T[:, 2]); wz = np.interp(t, T[:, 0], T[:, 3])
        u = P[:, :3] / np.maximum(np.linalg.norm(P[:, :3], axis=1)[:, None], 1e-6)
        pred = -(u @ np.array([vx, vy + wz * RADAR_X, 0.0]))
        bad = np.abs(P[:, 3]) > a.absurd
        if bad.any():
            absurd_t.append((t - t0, int(bad.sum()), len(P), vx, wz))
        rows.append(np.column_stack([np.full(len(P), vx), pred, P[:, 3], bad]))
    R = np.concatenate(rows)
    bands = {}
    for lo, hi in ((0, 0.5), (0.5, 3), (3, 6), (6, 9), (9, 99)):
        sel = (R[:, 0] >= lo) & (R[:, 0] < hi)
        ok = sel & (R[:, 3] == 0) & (np.abs(R[:, 1]) > 1.0)
        bands[f"{lo}-{hi} m/s"] = {
            "detections": int(sel.sum()), "absurd": int((sel & (R[:, 3] == 1)).sum()),
            "ratio_median": round(float(np.median(R[ok, 2] / R[ok, 1])), 3) if ok.sum() > 20 else None,
            "ratio_p10_p90": [round(float(np.percentile(R[ok, 2] / R[ok, 1], q)), 3) for q in (10, 90)]
            if ok.sum() > 20 else None}
    res["radar_by_ego_speed"] = bands
    res["absurd_scans"] = {"count": len(absurd_t), "first_10": [
        {"t_s": round(x[0], 2), "absurd": x[1], "of": x[2], "ego_speed": round(x[3], 2),
         "yaw_rate_deg_s": round(float(np.degrees(x[4])), 1)} for x in absurd_t[:10]]}

    # 2. steering vs yaw spikes during the straight stretch (3-29 s)
    seg = (S[:, 0] - t0 > 3) & (S[:, 0] - t0 < 29)
    dS = np.diff(np.degrees(S[seg, 1]))
    w_true_at_e = np.interp(E[:, 0], T[:, 0], T[:, 3])
    eseg = (E[:, 0] - t0 > 3) & (E[:, 0] - t0 < 29)
    spikes = eseg & (np.abs(np.degrees(E[:, 1] - w_true_at_e)) > 3.0)
    spike_t = E[spikes, 0]
    jump_t = S[seg][1:][np.abs(dS) > 10.0, 0] if len(dS) else np.array([])
    near = [bool(np.any(np.abs(jump_t - s) < 0.06)) for s in spike_t] if len(jump_t) else []
    res["steering_vs_yaw_spikes_3_29s"] = {
        "steering_wheel_step_deg_abs_p50_p99_max": [round(float(np.percentile(np.abs(dS), q)), 2) for q in (50, 99)]
        + [round(float(np.abs(dS).max()), 2)] if len(dS) else None,
        "steering_jumps_over_10deg": int(len(jump_t)), "yaw_spikes_over_3deg_s": int(spikes.sum()),
        "spikes_within_60ms_of_a_steering_jump_pct": round(100 * float(np.mean(near)), 1) if near else None}

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    names = list(bands); vals = [bands[k]["ratio_median"] or 0 for k in names]
    b = ax[0].bar(names, vals, color="#2a6fdb")
    ax[0].axhline(1.0, color="#c0392b", ls="--", lw=1); ax[0].axhline(2.0, color="#888", ls=":", lw=1)
    for bar, k in zip(b, names):
        ax[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                   f"{bands[k]['ratio_median']}\nabsurd {bands[k]['absurd']}", ha="center", fontsize=8)
    ax[0].set(ylabel="CARLA radar / correct static value", xlabel="ego speed band",
              title="radar velocity factor by ego speed", ylim=(0, 2.8))
    m = (S[:, 0] - t0 > 3) & (S[:, 0] - t0 < 29)
    ax[1].plot(S[m, 0] - t0, np.degrees(S[m, 1]), color="#e67e22", lw=1)
    ax[1].set(xlabel="sim time (s)", ylabel="steering-wheel angle (deg)", title="steering signal (3-29 s)")
    me = (E[:, 0] - t0 > 3) & (E[:, 0] - t0 < 29); mt = (T[:, 0] - t0 > 3) & (T[:, 0] - t0 < 29)
    ax[2].plot(T[mt, 0] - t0, np.degrees(T[mt, 3]), color="#888", lw=2.5, label="truth")
    ax[2].plot(E[me, 0] - t0, np.degrees(E[me, 1]), color="#2a6fdb", lw=1, label="ego_motion node")
    ax[2].set(xlabel="sim time (s)", ylabel="yaw rate (deg/s)", title="yaw rate (3-29 s)")
    ax[2].legend(fontsize=8, frameon=False)
    for x in ax:
        for s in ("top", "right"):
            x.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(out.with_suffix(".png"), dpi=140)
    print(f"saved {out} and {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
