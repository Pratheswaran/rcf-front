#!/usr/bin/env python3
"""Check radar_health_node on a replayed recording against the Python reference (v1.1, REQ_SYS_007 / 008).

Records /ego/radar_health while the recording is replayed, then recomputes every scan in Python from the bag:
rear-wheel speed and IMU yaw rate interpolated at the scan time, radar Doppler ego-velocity (rcf.ego.radar_ego),
the consistency monitor and the misalignment estimator (rcf.ego.consistency / misalignment). Checks:
  * logic, exact: the Python ConsistencyMonitor / MisalignmentEstimator fed with the node's own inputs give the
    node's states, used flags and estimates (the core is golden-tested; this proves the node wiring)
  * inputs: node v_can and yaw rate = Python interpolation (1e-9); radar fits valid on the same scans (>= 95 %),
    node v_radar vs Python v_radar (RANSAC samples differ: median |diff| < 0.02 m/s)
  * behaviour: |v_can - v_radar| while moving, INCONSISTENT scans (0 expected on a clean drive), final
    misalignment estimate; with --fault (wheel faults from inject_faults.py): time to the first INCONSISTENT
Example (run_radar_health_replay.sh does this): python tools/replay/check_radar_health.py --bag outputs/mcap/scene-0061
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.qos import QoSProfile
from rosbags.highlevel import AnyReader

from rcf_msgs.msg import RadarHealth

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "perception"))
from rcf.ego.consistency import INCONSISTENT, OK, PENDING, ConsistencyMonitor  # noqa: E402
from rcf.ego.misalignment import MisalignmentEstimator, expected_sensor_velocity, scan_angle  # noqa: E402
from rcf.ego.radar_ego import radial_geometry, ransac_sensor_velocity, sensor_to_ego_velocity  # noqa: E402

CODE = {OK: 0, PENDING: 1, INCONSISTENT: 2}


def sec(st) -> float:
    return int(st.sec) + int(st.nanosec) * 1e-9


def quat_to_r2(q) -> np.ndarray:
    w, x, y, z = q.w, q.x, q.y, q.z
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z)]])


def load_bag(bag: Path, radius: float, delay: float, imu_sign: float, radar_frame: str):
    wheel, imu, scans, mount = [], [], [], None
    with AnyReader([bag]) as reader:
        for conn, _, raw in reader.messages():
            if conn.topic not in ("/vehicle/wheel_speeds", "/vehicle/imu", "/radar/front/points", "/tf"):
                continue
            m = reader.deserialize(raw, conn.msgtype)
            if conn.topic == "/vehicle/wheel_speeds":
                v = np.asarray(m.velocity, dtype=np.float64)
                wheel.append((sec(m.header.stamp) - delay, 0.5 * (v[2] + v[3]) * 2.0 * np.pi * radius / 60.0))
            elif conn.topic == "/vehicle/imu":
                imu.append((sec(m.header.stamp), imu_sign * m.angular_velocity.z))
            elif conn.topic == "/tf":
                for tr in m.transforms:
                    if mount is None and tr.header.frame_id == "base_link" and tr.child_frame_id == radar_frame:
                        mount = (np.array([tr.transform.translation.x, tr.transform.translation.y]),
                                 quat_to_r2(tr.transform.rotation))
            else:
                names = [f.name for f in m.fields]
                pts = np.frombuffer(bytes(m.data), dtype=np.float32).reshape(-1, len(names)).astype(np.float64)
                cols = {k: pts[:, names.index(k)] for k in ("x", "y", "vx", "vy")}
                scans.append((sec(m.header.stamp), cols))
    return np.array(sorted(wheel)), np.array(sorted(imu)), scans, mount


def interp(t, s):
    return float(np.interp(t, s[:, 0], s[:, 1], left=np.nan, right=np.nan))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bag", default="outputs/mcap/scene-0061")
    ap.add_argument("--fault", default=None, help="<bag>.fault.json of a wheel fault (inject_faults.py)")
    ap.add_argument("--doppler-sign", type=float, default=1.0)
    ap.add_argument("--wheel-radius", type=float, default=0.302)
    ap.add_argument("--wheel-delay", type=float, default=0.0)
    ap.add_argument("--imu-sign", type=float, default=1.0)
    ap.add_argument("--radar-frame", default="radar_front")
    ap.add_argument("--moving", type=float, default=1.0, help="m/s: speed above which differences are summarised")
    ap.add_argument("--idle", type=float, default=4.0)
    ap.add_argument("--timeout", type=float, default=240.0)
    ap.add_argument("--out", default="outputs/replay/radar_health_check.json")
    a = ap.parse_args()

    rclpy.init()
    node = rclpy.create_node("check_radar_health")
    got, last = [], [0.0]

    def on_health(m):
        got.append(m)
        last[0] = time.monotonic()

    node.create_subscription(RadarHealth, "/ego/radar_health", on_health, QoSProfile(depth=200))
    t_start = time.monotonic()
    while time.monotonic() - t_start < a.timeout:
        rclpy.spin_once(node, timeout_sec=0.1)
        if last[0] and time.monotonic() - last[0] > a.idle:
            break
    node.destroy_node()
    rclpy.shutdown()
    if not got:
        sys.exit("no /ego/radar_health messages recorded")

    wheel, imu, scans, mount = load_bag(Path(a.bag), a.wheel_radius, a.wheel_delay, a.imu_sign, a.radar_frame)
    if mount is None:
        sys.exit(f"no base_link -> {a.radar_frame} transform in the recording")
    mxy, r2 = mount
    py = {}
    rng = np.random.default_rng(0)
    for t, c in scans:
        u, vr = radial_geometry(c["x"], c["y"], c["vx"], c["vy"])
        v_s, inl = ransac_sensor_velocity(u, a.doppler_sign * vr, rng=rng)
        v_can, w = interp(t, wheel), interp(t, imu)
        v_rad = float("nan")
        if v_s is not None and np.isfinite(w):
            v_rad = float(sensor_to_ego_velocity(r2 @ v_s, mxy, w)[0])
        ang = float("nan")
        if v_s is not None and np.isfinite(v_can) and np.isfinite(w):
            ang = scan_angle(expected_sensor_velocity(v_can, w, mxy, r2), v_s)
        py[round(t, 6)] = {"v_can": v_can, "w": w, "valid": v_s is not None, "v_radar": v_rad, "angle": ang}

    cons, est = ConsistencyMonitor(), MisalignmentEstimator()
    py_est = MisalignmentEstimator()
    state_fail = used_fail = est_fail = input_fail = 0
    valid_same = matched = 0
    dv, gap_moving, states = [], [], []
    for m in got:
        t = sec(m.header.stamp)
        nan = lambda x: None if not np.isfinite(x) else float(x)   # noqa: E731
        s = cons.update(t, nan(m.v_can), nan(m.v_radar))
        state_fail += CODE[s] != m.consistency
        ang = np.radians(m.scan_misalignment_deg) if np.isfinite(m.scan_misalignment_deg) else float("nan")
        used = est.update(ang, m.v_can, m.yaw_rate) if np.isfinite(m.v_can) and np.isfinite(m.yaw_rate) else False
        used_fail += bool(used) != bool(m.scan_used)
        e = np.degrees(est.estimate()) if est.count else float("nan")
        est_fail += not ((np.isnan(e) and np.isnan(m.misalignment_deg)) or abs(e - m.misalignment_deg) <= 1e-9)
        states.append((t, m.consistency))
        p = py.get(round(t, 6))
        if p is None:
            continue
        matched += 1
        if np.isfinite(m.v_can):
            input_fail += not (abs(p["v_can"] - m.v_can) <= 1e-9 and abs(p["w"] - m.yaw_rate) <= 1e-9)
        valid_same += p["valid"] == m.radar_fit_valid
        if np.isfinite(p["v_radar"]) and np.isfinite(m.v_radar):
            dv.append(abs(p["v_radar"] - m.v_radar))
        if np.isfinite(m.v_can) and np.isfinite(m.v_radar) and m.v_can > a.moving:
            gap_moving.append(abs(m.v_can - m.v_radar))
        if np.isfinite(p["angle"]) and np.isfinite(p["v_can"]) and np.isfinite(p["w"]):
            py_est.update(p["angle"], p["v_can"], p["w"])

    n = len(got)
    dv, gap_moving = np.array(dv), np.array(gap_moving)
    n_inc = sum(st == 2 for _, st in states)
    res = {"bag": a.bag, "scans_node": n, "scans_bag": len(scans), "matched": matched,
           "logic": {"state_mismatch": state_fail, "used_mismatch": used_fail, "estimate_mismatch": est_fail},
           "inputs": {"v_can_or_yaw_mismatch": input_fail, "fit_valid_agreement": valid_same / max(matched, 1),
                      "v_radar_abs_diff_median": float(np.median(dv)) if dv.size else None,
                      "v_radar_abs_diff_p95": float(np.percentile(dv, 95)) if dv.size else None},
           "moving_gap_mps": {"p50": float(np.median(gap_moving)), "p95": float(np.percentile(gap_moving, 95)),
                              "max": float(gap_moving.max())} if gap_moving.size else None,
           "inconsistent_scans": n_inc,
           "misalignment_deg": {"node": got[-1].misalignment_deg, "python_own_ransac": float(np.degrees(py_est.estimate()))
                                if py_est.count else None, "scans_used": int(got[-1].misalignment_scans)}}
    print(f"radar_health: {n} scans from the node, {len(scans)} in the recording, {matched} matched")
    print(f"logic (Python fed with the node's inputs): states {n - state_fail}/{n}, used flags {n - used_fail}/{n}, "
          f"estimates {n - est_fail}/{n} identical")
    print(f"inputs: v_can / yaw rate mismatches {input_fail}; radar fit valid on the same scans "
          f"{100 * res['inputs']['fit_valid_agreement']:.1f} %; |v_radar node - Python| median "
          f"{res['inputs']['v_radar_abs_diff_median']:.4f}, p95 {res['inputs']['v_radar_abs_diff_p95']:.4f} m/s")
    if res["moving_gap_mps"]:
        g = res["moving_gap_mps"]
        print(f"|v_can - v_radar| while moving: median {g['p50']:.3f}, p95 {g['p95']:.3f}, max {g['max']:.3f} m/s; "
              f"INCONSISTENT scans {n_inc}")
    md = res["misalignment_deg"]
    print(f"misalignment estimate: node {md['node']:+.3f} deg, Python with its own RANSAC "
          f"{md['python_own_ransac'] if md['python_own_ransac'] is None else round(md['python_own_ransac'], 3)} deg, "
          f"{md['scans_used']} scans used")
    ok = (state_fail == 0 and used_fail == 0 and est_fail == 0 and input_fail == 0
          and res["inputs"]["fit_valid_agreement"] >= 0.95 and dv.size and np.median(dv) < 0.02)
    if a.fault:
        f = json.loads(Path(a.fault).read_text())
        t_on, t_off = f["first_affected_ns"] * 1e-9, f["last_affected_ns"] * 1e-9
        first = next((t for t, st in states if st == 2 and t >= t_on), None)
        clear = next((t for t, st in states if t > t_off and st == 0), None)
        before = sum(st == 2 for t, st in states if t < t_on)
        res["fault"] = {"name": f["fault"], "detected_after_s": None if first is None else first - t_on,
                        "cleared_after_s": None if clear is None else clear - t_off, "inconsistent_before": before}
        print(f"FAULT {f['fault']}: " + ("not reported as INCONSISTENT" if first is None else
              f"INCONSISTENT {first - t_on:.2f} s after onset") +
              ("" if clear is None else f", OK again {clear - t_off:.2f} s after the fault ended") +
              f"; INCONSISTENT before the fault: {before}")
    else:
        ok = ok and n_inc == 0
    res["pass"] = bool(ok)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
