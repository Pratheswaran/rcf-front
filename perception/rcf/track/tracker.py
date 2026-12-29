"""Multi-object tracker for the fused detections (Week 10, Python prototype for the C++ node).

Per frame: predict every track to the frame time, associate detections of the same class by Hungarian
assignment on the squared Mahalanobis distance of position (gate chi2(2, 0.99) = 9.21), update matched
tracks with position and velocity (measurement noise = the detection's conformal covariance), start
tentative tracks from unmatched detections, confirm after M hits in the first N frames, delete after
too many misses. Existence probability: log-odds, + logit(score) per hit, - miss_penalty per miss.
Everything runs in a world (odometry) frame; outputs are converted to base_link by the caller.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from rcf.track.ukf import UKF, ctrv_f, ctrv_h, ctrv_Q, cv_f, cv_h, cv_Q

CLASSES = ("car", "truck_bus", "pedestrian", "cyclist")
CV_CLASSES = {2}            # pedestrians: constant velocity; the rest: CTRV
GATE_CHI2_2D = 9.21


@dataclass
class Det:
    x: float
    y: float
    vx: float
    vy: float
    cls: int
    score: float
    pos_var: float
    vel_var: float
    size: tuple = (4.5, 1.9, 1.6)
    yaw: float = 0.0


@dataclass
class TrackerParams:
    sigma_a: Dict[int, float] = field(default_factory=lambda: {0: 3.0, 1: 2.0, 2: 1.5, 3: 2.5})   # m/s^2
    sigma_w: Dict[int, float] = field(default_factory=lambda: {0: 0.6, 1: 0.4, 3: 1.0})           # rad/s^2
    confirm_hits: int = 2
    confirm_window: int = 3
    max_misses_tentative: int = 1
    max_misses_confirmed: int = 3
    miss_penalty: float = 1.0
    gate: float = GATE_CHI2_2D


class Track:
    _next_id = 1

    def __init__(self, d: Det, t: float):
        self.id, Track._next_id = Track._next_id, Track._next_id + 1
        self.cls, self.t, self.size, self.box_yaw = d.cls, t, d.size, d.yaw
        self.last_meas = np.array([d.x, d.y])   # position of the last detection used (diagnostics)
        self.hits, self.misses, self.age, self.confirmed = 1, 0, 1, False
        self.logit = float(np.log(max(d.score, 1e-3) / max(1 - d.score, 1e-3)))
        if d.cls in CV_CLASSES:
            self.model = "cv"
            P = np.diag([d.pos_var, d.pos_var, d.vel_var + 1.0, d.vel_var + 1.0])
            self.kf = UKF([d.x, d.y, d.vx, d.vy], P, cv_f)
        else:
            self.model = "ctrv"
            speed = float(np.hypot(d.vx, d.vy))
            yaw = float(np.arctan2(d.vy, d.vx)) if speed > 1.0 else d.yaw
            P = np.diag([d.pos_var, d.pos_var, d.vel_var + 1.0, 0.5 if speed > 1.0 else 1.5, 0.3])
            self.kf = UKF([d.x, d.y, speed, yaw, 0.0], P, ctrv_f, angle_idx=3)

    @property
    def h(self):
        return cv_h if self.model == "cv" else ctrv_h

    def predict(self, t: float, p: TrackerParams) -> None:
        dt = t - self.t
        if dt > 0:
            if self.model == "cv":
                Q = cv_Q(dt, p.sigma_a[self.cls])
            else:
                Q = ctrv_Q(self.kf.x, dt, p.sigma_a[self.cls], p.sigma_w.get(self.cls, 0.6))
            self.kf.predict(dt, Q)
            self.t = t

    def position_gate_distance(self, d: Det) -> float:
        zm, S, _ = self.kf.innovation(None, np.diag([d.pos_var, d.pos_var, d.vel_var, d.vel_var]), self.h)
        y = np.array([d.x, d.y]) - zm[:2]
        return float(y @ np.linalg.solve(S[:2, :2], y))

    def update(self, d: Det) -> None:
        self.kf.update([d.x, d.y, d.vx, d.vy], np.diag([d.pos_var, d.pos_var, d.vel_var, d.vel_var]), self.h)
        self.last_meas = np.array([d.x, d.y])
        self.size, self.box_yaw = d.size, d.yaw
        self.hits += 1
        self.misses = 0
        self.age += 1
        self.logit = float(np.clip(self.logit + np.log(max(d.score, 1e-3) / max(1 - d.score, 1e-3)), -10, 10))

    def miss(self, p: TrackerParams) -> None:
        self.misses += 1
        self.age += 1
        self.logit = float(np.clip(self.logit - p.miss_penalty, -10, 10))

    @property
    def existence(self) -> float:
        return float(1 / (1 + np.exp(-self.logit)))

    @property
    def position(self):
        return self.kf.x[:2]

    @property
    def velocity(self):
        x = self.kf.x
        return x[2:4].copy() if self.model == "cv" else np.array([x[2] * np.cos(x[3]), x[2] * np.sin(x[3])])

    @property
    def yaw_rate(self) -> float:
        return 0.0 if self.model == "cv" else float(self.kf.x[4])


class Tracker:
    def __init__(self, params: Optional[TrackerParams] = None):
        self.p = params or TrackerParams()
        self.tracks: List[Track] = []

    def step(self, t: float, dets: List[Det]) -> List[Track]:
        for tr in self.tracks:
            tr.predict(t, self.p)
        matched_t, matched_d = set(), set()
        for c in range(len(CLASSES)):
            ti = [i for i, tr in enumerate(self.tracks) if tr.cls == c]
            di = [j for j, d in enumerate(dets) if d.cls == c]
            if not ti or not di:
                continue
            cost = np.full((len(ti), len(di)), 1e6)
            for a, i in enumerate(ti):
                for b, j in enumerate(di):
                    m = self.tracks[i].position_gate_distance(dets[j])
                    if m <= self.p.gate:
                        cost[a, b] = m
            rows, cols = linear_sum_assignment(cost)
            for a, b in zip(rows, cols):
                if cost[a, b] < 1e6:
                    self.tracks[ti[a]].update(dets[di[b]])
                    matched_t.add(ti[a])
                    matched_d.add(di[b])
        for i, tr in enumerate(self.tracks):
            if i not in matched_t:
                tr.miss(self.p)
            if not tr.confirmed and tr.hits >= self.p.confirm_hits and tr.age <= self.p.confirm_window:
                tr.confirmed = True
        self.tracks = [tr for tr in self.tracks if tr.misses <= (self.p.max_misses_confirmed if tr.confirmed
                                                                   else self.p.max_misses_tentative)
                       and (tr.confirmed or tr.age <= self.p.confirm_window)]
        for j, d in enumerate(dets):
            if j not in matched_d:
                tr = Track(d, t)
                tr.confirmed = tr.hits >= self.p.confirm_hits      # confirm_hits = 1: output from birth
                self.tracks.append(tr)
        return self.tracks


def time_to_collision(rel_pos, rel_vel, length, width, ego_front_x: float = 3.4, corridor_half_width: float = 1.0):
    """Time until the object reaches the ego front, if it is in the ego corridor and closing (else inf).
    rel_pos / rel_vel: object position and velocity relative to the ego, base_link (x forward)."""
    x, y = rel_pos
    vx = rel_vel[0]
    gap = x - 0.5 * length - ego_front_x
    if abs(y) > corridor_half_width + 0.5 * width or vx >= -0.1 or gap < 0:
        return float("inf")
    return float(gap / -vx)
