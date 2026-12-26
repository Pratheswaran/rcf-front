"""CAN-vs-radar ego-speed consistency monitor (REQ_SYS_008).

Two independent speed sources should agree: rear-wheel odometry (CAN) and radar Doppler ego-velocity.
A persistent disagreement points to wheel slip, a wrong wheel radius, a stuck sensor, radar
misalignment or interference. Rule: flag INCONSISTENT when |v_can - v_radar| > threshold continuously
for longer than hold_s. Clear only after the speeds agree again for clear_s (hysteresis, no flicker).
A radar gap longer than max_gap_s restarts the timer: missing data is not evidence of disagreement.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

OK, PENDING, INCONSISTENT = "OK", "PENDING", "INCONSISTENT"


@dataclass
class ConsistencyMonitor:
    threshold_mps: float = 0.5
    hold_s: float = 1.0
    clear_s: float = 1.0
    max_gap_s: float = 0.5
    state: str = OK
    _bad_since: Optional[float] = None
    _good_since: Optional[float] = None
    _last_t: Optional[float] = None

    def update(self, t: float, v_can: float, v_radar: Optional[float]) -> str:
        if v_radar is None or v_can is None or v_radar != v_radar or v_can != v_can:  # missing / NaN
            return self.state
        if self._last_t is not None and t - self._last_t > self.max_gap_s:
            self._bad_since = self._good_since = None  # gap: restart both timers
        self._last_t = t
        if abs(v_can - v_radar) > self.threshold_mps:
            self._good_since = None
            if self._bad_since is None:
                self._bad_since = t
            if self.state != INCONSISTENT:
                self.state = INCONSISTENT if t - self._bad_since > self.hold_s else PENDING
        else:
            self._bad_since = None
            if self.state == INCONSISTENT:
                if self._good_since is None:
                    self._good_since = t
                if t - self._good_since >= self.clear_s:
                    self.state = OK
            else:
                self.state = OK
        return self.state
