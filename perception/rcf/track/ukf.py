"""Unscented Kalman filter and the two motion models of the tracker (Week 10).

States (world/odometry frame, planar):
  CTRV  [x, y, v, yaw, yaw_rate]  constant turn rate and velocity (vehicles, cyclists)
  CV    [x, y, vx, vy]            constant velocity (pedestrians)
Process noise comes from random accelerations (longitudinal acceleration and yaw acceleration for CTRV,
2D acceleration for CV) mapped into the state over dt.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class UKF:
    """Additive-noise UKF (Van der Merwe sigma points). angle_idx: state index of an angle (wrapped)."""

    total_repairs = 0   # over all filters: how often P needed a PSD repair

    def __init__(self, x, P, fx: Callable, angle_idx: Optional[int] = None, alpha: float = 1.0, beta: float = 2.0,
                 kappa: float = 0.0):
        self.x, self.P, self.fx, self.angle_idx = np.asarray(x, float), np.asarray(P, float), fx, angle_idx
        n = len(self.x)
        lam = alpha ** 2 * (n + kappa) - n
        self.c = n + lam
        self.wm = np.full(2 * n + 1, 0.5 / self.c)
        self.wc = self.wm.copy()
        self.wm[0] = lam / self.c
        self.wc[0] = lam / self.c + (1 - alpha ** 2 + beta)
        self.repairs = 0   # times P had to be repaired (reported, should stay rare)
        self.angle_caps = 0   # times the heading variance was capped (sigma points within +-90 deg)

    def _sigma(self):
        n = len(self.x)
        P = 0.5 * (self.P + self.P.T) + 1e-9 * np.eye(n)
        w, V = np.linalg.eigh(P)
        if w.min() < 1e-9:
            # rounding made P indefinite (P - K S K^T): repair with the nearest PSD matrix. The decision uses
            # eigenvalues, not a failed Cholesky, so Python and C++ (rcf_tracker) repair in the same frames.
            P = (V * np.maximum(w, 1e-9)) @ V.T
            self.P = P
            self.repairs += 1
            UKF.total_repairs += 1
        P = self._cap_angle(P)
        S = np.linalg.cholesky(self.c * P)
        return np.vstack([self.x, self.x + S.T, self.x - S.T])

    def _cap_angle(self, P):
        """Scale the angle row/column (keeps P positive definite) so the sigma-point spread sqrt(c P_aa) of the
        heading stays <= pi/2: a heading uncertainty beyond +-90 deg is not representable by sigma points, and
        wrapping near +-180 deg is discontinuous (1e-16 rounding flips a point between +pi and -pi)."""
        a = self.angle_idx
        if a is None:
            return P
        cap = (np.pi / 2) ** 2 / self.c
        if P[a, a] > cap:
            f = np.sqrt(cap / P[a, a])
            P = P.copy()
            P[a, :] *= f
            P[:, a] *= f
            self.P = P
            self.angle_caps += 1
        return P

    def _mean(self, pts, w, angle):
        m = w @ pts
        if angle is not None:
            m[angle] = np.arctan2(w @ np.sin(pts[:, angle]), w @ np.cos(pts[:, angle]))
        return m

    def _diff(self, a, b, angle):
        d = a - b
        if angle is not None:
            d[..., angle] = wrap(d[..., angle])
        return d

    def predict(self, dt: float, Q: np.ndarray) -> None:
        pts = np.array([self.fx(s, dt) for s in self._sigma()])
        self.x = self._mean(pts, self.wm, self.angle_idx)
        d = self._diff(pts, self.x, self.angle_idx)
        self.P = (self.wc[:, None] * d).T @ d + Q
        self._pred_pts = pts

    def innovation(self, z, R, hx: Callable):
        """Predicted measurement, innovation covariance S and cross covariance (no state change)."""
        pts = self._sigma()
        zs = np.array([hx(s) for s in pts])
        zm = self.wm @ zs
        dz = zs - zm
        dx = self._diff(pts, self.x, self.angle_idx)
        S = (self.wc[:, None] * dz).T @ dz + R
        Pxz = (self.wc[:, None] * dx).T @ dz
        return zm, S, Pxz

    def update(self, z, R, hx: Callable) -> float:
        """Measurement update; returns the squared Mahalanobis distance of the innovation."""
        zm, S, Pxz = self.innovation(z, R, hx)
        y = np.asarray(z, float) - zm
        K = Pxz @ np.linalg.inv(S)
        self.x = self.x + K @ y
        if self.angle_idx is not None:
            self.x[self.angle_idx] = wrap(self.x[self.angle_idx])
        self.P = self.P - K @ S @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        return float(y @ np.linalg.solve(S, y))


# --- motion models -------------------------------------------------------------------------------------------

def ctrv_f(s, dt):
    x, y, v, yaw, w = s
    if abs(w) > 1e-4:
        x += v / w * (np.sin(yaw + w * dt) - np.sin(yaw))
        y += v / w * (np.cos(yaw) - np.cos(yaw + w * dt))
    else:
        x += v * np.cos(yaw) * dt
        y += v * np.sin(yaw) * dt
    return np.array([x, y, v, wrap(yaw + w * dt), w])


def ctrv_Q(s, dt, sigma_a, sigma_w):
    c, si = np.cos(s[3]), np.sin(s[3])
    G = np.array([[0.5 * dt ** 2 * c, 0], [0.5 * dt ** 2 * si, 0], [dt, 0], [0, 0.5 * dt ** 2], [0, dt]])
    return G @ np.diag([sigma_a ** 2, sigma_w ** 2]) @ G.T + 1e-6 * np.eye(5)


def ctrv_h(s):
    """Detection measurement: position and velocity over ground."""
    return np.array([s[0], s[1], s[2] * np.cos(s[3]), s[2] * np.sin(s[3])])


def cv_f(s, dt):
    return np.array([s[0] + s[2] * dt, s[1] + s[3] * dt, s[2], s[3]])


def cv_Q(dt, sigma_a):
    g = np.array([[0.5 * dt ** 2, 0], [0, 0.5 * dt ** 2], [dt, 0], [0, dt]])
    return g @ (sigma_a ** 2 * np.eye(2)) @ g.T + 1e-6 * np.eye(4)


def cv_h(s):
    return np.array([s[0], s[1], s[2], s[3]])
