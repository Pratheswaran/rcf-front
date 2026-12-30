"""AEB demo consumer: staged forward-collision warning and braking from tracked objects (Week 10).

Reference implementation for the C++ node ros2_ws/src/rcf_aeb_demo (same logic, same arithmetic; the replay
check compares them frame by frame). A demonstration consumer of the perception output, NOT a production
AEB: no driver-override logic, no brake-system model, thresholds are demo values, not calibrated.

Per frame:
1. Path model: the ego drives a circular arc of curvature kappa = yaw_rate / speed ("curved", default) or
   straight ahead ("straight"). An object is in path if its lateral offset from the arc,
   y - kappa x^2 / 2 (small-angle approximation), is within the corridor half width + half its width.
2. Time-to-collision along the path: gap = x - length/2 - ego_front_x, closing speed from the relative
   velocity in the rotating ego frame, rel_vx = vx - v_ego + yaw_rate * y; required deceleration to
   avoid it if the object keeps its speed, a_req = rel_vx^2 / (2 gap).
3. Critical target = in-path object with existence >= min_existence and the smallest TTC. Oncoming objects
   (ground velocity towards the ego faster than 2 m/s) are ignored: head-on is out of scope (FMVSS 127 tests
   lead-vehicle and pedestrian scenarios; production treats head-on / turn-across-path as separate functions).
4. Staged state machine OFF / STANDBY / FCW / PARTIAL_BRAKE / FULL_BRAKE: escalate when the TTC is below
   the stage threshold for confirm_s (filters one-frame ghosts); de-escalate when it is above threshold +
   hysteresis_s for release_s; full braking is latched until the ego stops or no target is in path for
   release_s. Degraded mode (from the safety monitor) caps new escalations at FCW; braking already in
   progress continues. Below min_speed no new activation (state OFF); braking ends at stop_speed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional

OFF, STANDBY, FCW, PARTIAL_BRAKE, FULL_BRAKE = range(5)
STATE_NAMES = ("OFF", "STANDBY", "FCW", "PARTIAL_BRAKE", "FULL_BRAKE")


@dataclass
class AebParams:
    min_speed: float = 2.8           # m/s (10 km/h): no new activation below
    stop_speed: float = 0.3          # m/s: braking ends (handover to the driver)
    ttc_fcw: float = 2.6             # s
    ttc_partial: float = 1.6         # s
    ttc_full: float = 1.0            # s
    hysteresis_s: float = 0.3        # s added to the thresholds for de-escalation
    confirm_s: float = 0.15          # s a stage must be requested before it is entered
    release_s: float = 0.3           # s a lower stage must be requested before it is entered
    decel_partial: float = 4.0       # m/s^2
    decel_full: float = 9.0          # m/s^2
    min_existence: float = 0.5
    ego_front_x: float = 3.4         # m, base_link (rear axle) to front bumper
    corridor_half_width: float = 1.0  # m
    curved_path: bool = True
    min_speed_for_curvature: float = 1.0   # m/s; below, the path is straight
    # offline-only variant (not in the C++ node; default off keeps both identical): an object counts as in path
    # if its predicted lateral position when it reaches the ego front is inside the corridor (crossing objects
    # that leave the path in time are ignored, objects cutting in are included)
    lateral_prediction: bool = False
    # ignore oncoming objects (ground velocity towards the ego faster than oncoming_speed). Default on since the
    # Week 10 campaign (2 of 3 nuisance activations were oncoming cars reached by the curved path); in scope of
    # FMVSS 127 (lead-vehicle and pedestrian scenarios). Trade-off: no reaction to head-on threats.
    ignore_oncoming: bool = True
    oncoming_speed: float = 2.0      # m/s


@dataclass
class Target:
    track_id: int
    x: float
    y: float
    vx: float            # velocity over ground in base_link
    vy: float
    length: float
    width: float
    existence: float


@dataclass
class Command:
    state: int
    target_id: int       # 0 = none
    ttc: float           # inf if none
    required_decel: float
    requested_decel: float


def path_ttc(t: Target, ego_v: float, ego_w: float, p: AebParams):
    """(ttc, required deceleration) of one object along the ego path; (inf, 0) if not in path or not closing."""
    if p.ignore_oncoming and t.vx < -p.oncoming_speed:
        return math.inf, 0.0
    kappa = ego_w / ego_v if p.curved_path and ego_v > p.min_speed_for_curvature else 0.0
    lateral = t.y - 0.5 * kappa * t.x * t.x
    gap = t.x - 0.5 * t.length - p.ego_front_x
    rel_vx = t.vx - ego_v + ego_w * t.y
    if p.lateral_prediction:
        if gap < 0 or rel_vx >= -0.1:
            return math.inf, 0.0
        ttc = gap / -rel_vx
        rel_vy = t.vy - ego_w * t.x
        x_hit = p.ego_front_x + 0.5 * t.length
        lateral = t.y + rel_vy * ttc - 0.5 * kappa * x_hit * x_hit
        if abs(lateral) > p.corridor_half_width + 0.5 * t.width:
            return math.inf, 0.0
        return ttc, rel_vx * rel_vx / (2.0 * gap) if gap > 0 else math.inf
    if abs(lateral) > p.corridor_half_width + 0.5 * t.width or gap < 0 or rel_vx >= -0.1:
        return math.inf, 0.0
    return gap / -rel_vx, rel_vx * rel_vx / (2.0 * gap) if gap > 0 else math.inf


class Aeb:
    def __init__(self, params: Optional[AebParams] = None):
        self.p = params or AebParams()
        self.state = OFF
        self.esc_since: Optional[float] = None   # time the current escalation request started
        self.rel_since: Optional[float] = None   # time the current release request started

    def _level(self, ttc: float, offset: float) -> int:
        p = self.p
        if ttc <= p.ttc_full + offset:
            return FULL_BRAKE
        if ttc <= p.ttc_partial + offset:
            return PARTIAL_BRAKE
        if ttc <= p.ttc_fcw + offset:
            return FCW
        return STANDBY

    def step(self, t: float, ego_v: float, ego_w: float, targets: List[Target], degraded: bool = False) -> Command:
        p = self.p
        best_id, best_ttc, best_req = 0, math.inf, 0.0
        for tg in targets:
            if tg.existence < p.min_existence:
                continue
            ttc, req = path_ttc(tg, ego_v, ego_w, p)
            if ttc < best_ttc:
                best_id, best_ttc, best_req = tg.track_id, ttc, req
        braking = self.state in (PARTIAL_BRAKE, FULL_BRAKE)
        if braking and ego_v <= p.stop_speed:
            self.state, self.esc_since, self.rel_since = STANDBY, None, None
            braking = False
        if not braking and ego_v < p.min_speed:
            self.state, self.esc_since, self.rel_since = OFF, None, None
        else:
            if self.state == OFF:
                self.state = STANDBY
            up = self._level(best_ttc, 0.0)
            hold = self._level(best_ttc, p.hysteresis_s)
            if degraded:
                up, hold = min(up, FCW), min(hold, FCW)
            if up > self.state:
                self.rel_since = None
                if self.esc_since is None:
                    self.esc_since = t
                if t - self.esc_since >= p.confirm_s:
                    self.state, self.esc_since = up, None
            else:
                self.esc_since = None
                latched = self.state == FULL_BRAKE and not math.isinf(best_ttc)
                if hold < self.state and not latched:
                    if self.rel_since is None:
                        self.rel_since = t
                    if t - self.rel_since >= p.release_s:
                        self.state, self.rel_since = (hold if self.state != FULL_BRAKE else STANDBY), None
                else:
                    self.rel_since = None
        decel = {PARTIAL_BRAKE: p.decel_partial, FULL_BRAKE: p.decel_full}.get(self.state, 0.0)
        return Command(self.state, best_id, best_ttc, best_req, decel)


def simulate_approach(v0: float, gap0: float, degraded: bool = False, dt: float = 0.08, curved: bool = True,
                      target_vx: float = 0.0, yaw_rate: float = 0.0, target_y: float = 0.0, duration: float = 12.0):
    """Closed-loop toy: ego at v0 approaching a target (constant velocity) ahead; the ego decelerates with the
    requested deceleration. Returns (list of (t, state, gap, ego_v), minimum gap). Used by the unit tests
    of both implementations."""
    aeb = Aeb(AebParams(curved_path=curved))
    ego_x, v, obj_x, t = 0.0, v0, gap0 + 3.4 + 2.25, 0.0
    log, min_gap = [], math.inf
    while t <= duration:
        tg = Target(1, obj_x - ego_x, target_y, target_vx, 0.0, 4.5, 1.9, 0.99)
        cmd = aeb.step(t, v, yaw_rate, [tg], degraded)
        gap = obj_x - ego_x - 2.25 - 3.4
        min_gap = min(min_gap, gap)
        log.append((t, cmd.state, gap, v))
        if gap <= 0:
            break
        v = max(0.0, v - cmd.requested_decel * dt)
        ego_x += v * dt
        obj_x += target_vx * dt
        t += dt
    return log, min_gap
