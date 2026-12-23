"""Extended Kalman filter for longitudinal speed and yaw rate (prototype of the C++ ego_motion node).

State x = [v, yaw_rate, accel, gyro_bias]
  v          longitudinal speed (m/s)
  yaw_rate   (rad/s)
  accel      longitudinal acceleration (m/s^2), random walk
  gyro_bias  IMU yaw-rate bias (rad/s), slow random walk
Measurements
  wheel      v                                   (rear wheels, calibrated radius)
  imu        yaw_rate + gyro_bias                (IMU z gyro)
  bicycle    0 = yaw_rate - kappa * v            (kinematic bicycle constraint, kappa from steering)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class EkfNoise:
    accel_jerk: float = 2.0        # m/s^3, process noise driving accel
    yaw_acc: float = 0.5           # rad/s^2, process noise driving yaw rate
    bias_walk: float = 1e-4        # rad/s / sqrt(s)
    wheel: float = 0.05            # m/s
    imu: float = 0.01              # rad/s
    bicycle: float = 0.02          # rad/s (model error: slip, steering compliance)


class SpeedYawEKF:
    def __init__(self, noise: EkfNoise = EkfNoise(), v0: float = 0.0):
        self.n = noise
        self.x = np.array([v0, 0.0, 0.0, 0.0])
        self.P = np.diag([1.0, 0.1, 1.0, 0.01 ** 2])

    def predict(self, dt: float) -> None:
        if dt <= 0:
            return
        F = np.eye(4)
        F[0, 2] = dt
        self.x = F @ self.x
        q = self.n
        Q = np.zeros((4, 4))
        # constant-acceleration block for [v, a] driven by white jerk
        Q[np.ix_([0, 2], [0, 2])] = q.accel_jerk ** 2 * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
        Q[1, 1] = q.yaw_acc ** 2 * dt
        Q[3, 3] = q.bias_walk ** 2 * dt
        self.P = F @ self.P @ F.T + Q

    def _update(self, z: float, h: float, H: np.ndarray, sigma: float, gate: float = 5.0) -> bool:
        S = float(H @ self.P @ H + sigma ** 2)
        innov = z - h
        if innov ** 2 / S > gate ** 2:  # outlier rejection (Mahalanobis gate)
            return False
        K = self.P @ H / S
        self.x = self.x + K * innov
        I_KH = np.eye(4) - np.outer(K, H)
        self.P = I_KH @ self.P @ I_KH.T + np.outer(K, K) * sigma ** 2  # Joseph form: stays symmetric PSD
        return True

    def update_wheel(self, v_meas: float) -> bool:
        return self._update(v_meas, self.x[0], np.array([1.0, 0, 0, 0]), self.n.wheel)

    def update_imu(self, yaw_rate_meas: float) -> bool:
        return self._update(yaw_rate_meas, self.x[1] + self.x[3], np.array([0, 1.0, 0, 1.0]), self.n.imu)

    def update_bicycle(self, kappa: float) -> bool:
        """kappa = tan(delta_f) / L (1/m); constraint yaw_rate = kappa * v."""
        h = self.x[1] - kappa * self.x[0]
        return self._update(0.0, h, np.array([-kappa, 1.0, 0, 0]), self.n.bicycle)


def run_ekf(events, noise: EkfNoise = EkfNoise(), use=("wheel", "imu", "bicycle")):
    """Run the filter over time-sorted events [(t, kind, value)], kind in wheel/imu/bicycle.

    Returns (t, states (N, 4), std (N, 4)) after each processed event.
    """
    ekf = SpeedYawEKF(noise)
    t_prev = None
    ts, xs, ss = [], [], []
    for t, kind, value in events:
        if kind not in use or not np.isfinite(value):
            continue
        if t_prev is None:
            if kind != "wheel":
                continue  # wait for the first wheel speed: starting at v = 0 at speed would gate out every
                          # later wheel reading (innovation >> 5 sigma) and the filter would coast for seconds
            ekf.x[0] = value
            ekf.P[0, 0] = noise.wheel ** 2
            t_prev = t
        else:
            ekf.predict(t - t_prev)
            t_prev = t
            getattr(ekf, f"update_{kind}")(value)
        ts.append(t)
        xs.append(ekf.x.copy())
        ss.append(np.sqrt(np.diag(ekf.P)))
    return np.array(ts), np.array(xs).reshape(-1, 4), np.array(ss).reshape(-1, 4)
