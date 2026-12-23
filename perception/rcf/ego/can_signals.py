"""nuScenes CAN bus signals as time-aligned numpy arrays, plus wheel-speed conversion.

Signals used (nuScenes CAN bus expansion):
  pose          50 Hz   localisation output: vel (ego frame, m/s), rotation_rate (rad/s), accel (m/s^2)
                        -> used as the REFERENCE ("ground truth") for speed and yaw rate
  zoe_veh_info  100 Hz  wheel speeds FL/FR/RL/RR in rpm (timestamp = receive time)
  steeranglefeedback 100 Hz  steering wheel angle, rad, positive = left
  ms_imu        100 Hz  IMU rotation_rate (rad/s), linear_accel (m/s^2)
The wheel radius is not documented, so it is calibrated from data (see calibrate_wheel_radius).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TYRE_SPEC_RADIUS_M = 0.310  # 195/55 R16: (16 * 25.4 mm + 2 * 0.55 * 195 mm) / 2 = 310 mm (unloaded)


@dataclass
class SceneCan:
    scene: str
    pose_t: np.ndarray        # (N,) seconds since scene start
    pose_vel: np.ndarray      # (N, 3) ego-frame velocity, m/s
    pose_yaw_rate: np.ndarray  # (N,) rad/s
    pose_accel: np.ndarray    # (N, 3) m/s^2
    wheel_t: np.ndarray       # (M,) seconds
    wheel_rpm: np.ndarray     # (M, 4) FL, FR, RL, RR
    steer_t: np.ndarray       # (K,) seconds
    steer_rad: np.ndarray     # (K,) steering-wheel angle, positive = left
    imu_t: np.ndarray         # (L,) seconds
    imu_yaw_rate: np.ndarray  # (L,) rad/s
    t0_us: int                # absolute start time (microseconds)


def _arr(msgs, key):
    return np.array([m[key] for m in msgs], dtype=np.float64)


def load_scene_can(can, scene: str) -> SceneCan:
    """Read the CAN messages of one scene (can = nuscenes NuScenesCanBus)."""
    pose = can.get_messages(scene, "pose", print_warnings=False)
    wheel = can.get_messages(scene, "zoe_veh_info", print_warnings=False)
    steer = can.get_messages(scene, "steeranglefeedback", print_warnings=False)
    imu = can.get_messages(scene, "ms_imu", print_warnings=False)
    t0 = min(int(pose[0]["utime"]), int(wheel[0]["utime"]))

    def t(msgs):
        return (_arr(msgs, "utime") - t0) * 1e-6

    return SceneCan(
        scene=scene,
        pose_t=t(pose), pose_vel=_arr(pose, "vel"), pose_yaw_rate=_arr(pose, "rotation_rate")[:, 2],
        pose_accel=_arr(pose, "accel"),
        wheel_t=t(wheel),
        wheel_rpm=np.column_stack([_arr(wheel, k) for k in
                                   ("FL_wheel_speed", "FR_wheel_speed", "RL_wheel_speed", "RR_wheel_speed")]),
        steer_t=t(steer), steer_rad=_arr(steer, "value"),
        imu_t=t(imu), imu_yaw_rate=_arr(imu, "rotation_rate")[:, 2],
        t0_us=t0,
    )


def rpm_to_mps(rpm: np.ndarray, radius_m: float) -> np.ndarray:
    """Wheel rotation (rpm) -> rolling speed (m/s) for a given effective radius."""
    return np.asarray(rpm) * 2.0 * np.pi * radius_m / 60.0


def interp(t_query: np.ndarray, t_src: np.ndarray, x_src: np.ndarray) -> np.ndarray:
    """Linear interpolation of (N,) or (N, k) signals; outside the source range -> NaN."""
    x_src = np.asarray(x_src, dtype=np.float64)
    cols = x_src.reshape(len(t_src), -1)
    out = np.column_stack([np.interp(t_query, t_src, c, left=np.nan, right=np.nan) for c in cols.T])
    return out.reshape((len(t_query),) + x_src.shape[1:])


def calibrate_wheel_radius(rpm: np.ndarray, v_ref: np.ndarray, min_speed_mps: float = 1.0) -> float:
    """Least-squares effective radius from v_ref = rpm * 2*pi*r / 60 (fit through the origin).

    Uses samples above min_speed_mps: at very low speed the wheel-speed resolution and
    standstill dominate the error.
    """
    rpm, v_ref = np.asarray(rpm), np.asarray(v_ref)
    ok = np.isfinite(rpm) & np.isfinite(v_ref) & (v_ref > min_speed_mps)
    if ok.sum() < 10:
        raise ValueError("not enough moving samples to calibrate the wheel radius")
    k = float(np.dot(rpm[ok], v_ref[ok]) / np.dot(rpm[ok], rpm[ok]))  # m/s per rpm
    return k * 60.0 / (2.0 * np.pi)


def best_time_offset(t_ref, v_ref, t_sig, v_sig, offsets_s=np.arange(-0.15, 0.1501, 0.005)):
    """Find the delay d (seconds) that best aligns v_sig(t - d) with v_ref(t); positive d = signal is late."""
    errs = []
    for d in offsets_s:
        v = interp(t_ref, t_sig - d, v_sig)
        ok = np.isfinite(v)
        errs.append(np.sqrt(np.mean((v[ok] - v_ref[ok]) ** 2)) if ok.any() else np.inf)
    i = int(np.argmin(errs))
    return float(offsets_s[i]), float(errs[i])
