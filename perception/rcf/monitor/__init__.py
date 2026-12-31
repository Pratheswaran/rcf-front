"""Sensor health monitor and perception mode selection (Python prototype of rcf_safety_monitor, ADR-0011).

Per frame, cheap explicit checks on the raw inputs (no neural network):

camera  global contrast (std of grey levels): a black, white or frozen-uniform frame has almost none
        dark / saturated pixel fractions: exposure problems
        featureless tiles: share of image tiles with almost no texture (blockage, smear, fog, darkness)
        sharpness: variance of a Laplacian on a 4x4 block-averaged grey image (defocus, blur)
radar   number of detections in the accumulated scan

Mode selection (REQ_SYS_015/016/017):
    NOMINAL           fused model
    DEGRADED          fused model, degraded flag set (partial degradation of a sensor)
    FALLBACK_RADAR    camera lost -> radar-only model, degraded flag set
    FALLBACK_CAMERA   radar lost  -> camera-only model, degraded flag set
    UNAVAILABLE       both lost
A fallback is used only for TOTAL loss; partial degradations stay on the fused model, which is better
than either single sensor there (Week 6 robustness report).

Persistence: the per-frame decisions feed ``ModeStateMachine``, which enters a fallback after
`enter_frames` consecutive lost frames (2 frames = 200 ms at 10 Hz, REQ_SYS_017) and recovers after
`exit_frames` consecutive healthy frames (hysteresis).

Checks across frames and streams (added after the Step 65 fault campaign, thresholds from
tools/eval/stream_timing_study.py on nuScenes):
    frozen image   ``FrameChange``: mean absolute change of the block-grey grid against the previous frame,
                   from exact integer block sums. Below `cam_frozen_change` (0.2 grey levels; the smallest
                   change between real consecutive frames was 0.61, standstill included) the frame carries no
                   new information: it counts as a lost camera frame (same 2-frame debounce)
    stream stops   a node-level watchdog (no frame / scan for 0.25 s; longest normal gap 0.30 s camera with 2
                   of 197,465 gaps above 0.25 s, 0.23 s radar) passes `camera_stream_lost` /
                   `radar_stream_lost` to the state machine, which then enters the fallback at once: the
                   timeout already is the persistence check, debouncing it again doubled the latency
    blockage       ``TemporalBlockage`` (Week 12, ADR-0023): while the ego moves, a covered lens area stops
                   changing. A tile (8 x 14 grid) is stuck if its block-grey change against the newest frame
                   at least `cam_stuck_lag_s` old stays below `cam_stuck_change` and its mean grey lies in
                   [`cam_info_dark`, `cam_info_bright`] (clipped areas cannot change). The camera is blocked
                   (reason cam_blocked, DEGRADED) when the share of stuck tiles has been at least
                   `cam_stuck_share` for `cam_stuck_persist_s` of moving time; released after the same time
                   below. At or below `cam_stuck_min_speed` the check holds its state (a standing scene does
                   not change either). Thresholds from tools/eval/temporal_blockage_share.py: 755 trainval
                   drives (2 Hz) never reached 10 % stuck tiles at change < 0.5 (max 7.1 %); a 50 % blockage
                   with sensor noise never fell below 15.2 % (nuScenes-mini, 12 Hz). All integer sums,
                   bit-identical in C++
    ODD / inputs   (Week 13, REQ_SYS_016, ASIL C from the HARA): ``OddCheck`` flags ego speed above
                   `odd_max_speed` (70 km/h, released `odd_speed_hysteresis` below), and a node-level watchdog
                   flags no ego twist for `ego_timeout_s`; either one makes the state machine report
                   UNAVAILABLE at once (recovery after `exit_frames` healthy frames, as from any fallback)
"""
from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np

NOMINAL, DEGRADED, FALLBACK_RADAR, FALLBACK_CAMERA, UNAVAILABLE = (
    "NOMINAL", "DEGRADED", "FALLBACK_RADAR", "FALLBACK_CAMERA", "UNAVAILABLE")


@dataclass(frozen=True)
class Thresholds:
    cam_lost_std: float = 4.0          # grey-level std below this: no usable image
    # Provisional values from a few frames; calibrated on clean validation frames in the robustness run
    cam_featureless_frac: float = 0.25  # share of textureless tiles above this: degraded
    cam_tile_std: float = 4.0           # a tile with grey std below this is textureless
    cam_dark_frac: float = 0.30         # share of pixels below grey 20
    cam_saturated_frac: float = 0.10    # share of pixels above grey 250
    cam_sharpness: float = 150.0        # Laplacian variance (block-averaged) below this: blurred
    radar_lost_points: int = 0          # this many detections or fewer: radar lost
    cam_frozen_change: float = 0.2      # mean |change| of block grey vs previous frame below this: frozen
    cam_stuck_change: float = 0.5       # tile mean |grey change| over cam_stuck_lag_s below this: stuck
    cam_stuck_share: float = 0.11       # share of stuck tiles at or above this ...
    cam_stuck_persist_s: float = 0.5    # ... for this long while moving: camera blocked
    cam_stuck_lag_s: float = 1.0        # s between the compared frames
    cam_stuck_min_speed: float = 2.0    # m/s; at or below, the blockage check holds its state
    cam_info_dark: float = 10.0         # tiles with mean grey outside [dark, bright] cannot show change
    cam_info_bright: float = 245.0
    odd_max_speed: float = 70.0 / 3.6      # m/s; above: function unavailable (REQ_SYS_016)
    odd_speed_hysteresis: float = 2.0 / 3.6  # m/s below the limit before it is released
    ego_timeout_s: float = 0.2             # s without ego twist: function unavailable (node watchdog)


THRESHOLDS_FILE = Path(__file__).with_name("thresholds.json")   # written by tools/eval/calibrate_monitor.py


def load_thresholds(path: Path = THRESHOLDS_FILE) -> Thresholds:
    """Calibrated thresholds if the calibration file exists, else the provisional defaults."""
    if not Path(path).exists():
        return Thresholds()
    d = json.loads(Path(path).read_text())
    return Thresholds(**{f.name: d[f.name] for f in fields(Thresholds) if f.name in d})


DEFAULT_THRESHOLDS = load_thresholds()


def block_sums(image: np.ndarray) -> np.ndarray:
    """image (3, H, W) uint8 -> exact integer sums of R+G+B over 4x4 blocks (largest multiple-of-4 crop)."""
    g = image.astype(np.int64).sum(axis=0)
    H, W = (g.shape[0] // 4) * 4, (g.shape[1] // 4) * 4
    return g[:H, :W].reshape(H // 4, 4, W // 4, 4).sum(axis=(1, 3))


class FrameChange:
    """Mean absolute change of the block-grey grid against the previous frame [grey levels], computed from
    exact integer block sums (bit-identical in C++). inf for the first frame and after reset()."""

    def __init__(self):
        self._prev = None

    def update(self, image: np.ndarray) -> float:
        s = block_sums(image)
        change = float("inf") if self._prev is None or self._prev.shape != s.shape else \
            float(np.abs(s - self._prev).sum()) / (48.0 * s.size)
        self._prev = s
        return change

    def reset(self) -> None:
        self._prev = None


def stuck_share(now: np.ndarray, old: np.ndarray, thr: Thresholds, tiles=(8, 14)) -> float:
    """Share of tiles that did not change between two block-sum grids (exact integer sums; see TemporalBlockage)."""
    h, w = now.shape
    th, tw = h // tiles[0], w // tiles[1]
    d = np.abs(now - old)[:th * tiles[0], :tw * tiles[1]].reshape(tiles[0], th, tiles[1], tw).sum(axis=(1, 3))
    m = now[:th * tiles[0], :tw * tiles[1]].reshape(tiles[0], th, tiles[1], tw).sum(axis=(1, 3))
    n = 48 * th * tw                       # block sums are R+G+B over 16 pixels
    stuck = (d < thr.cam_stuck_change * n) & (m >= thr.cam_info_dark * n) & (m <= thr.cam_info_bright * n)
    return float(stuck.sum()) / stuck.size


class TemporalBlockage:
    """Covered-lens check across frames (ADR-0023). update(t, image, speed) -> blocked flag."""

    def __init__(self, thr: Thresholds = None):
        self.thr = thr or DEFAULT_THRESHOLDS
        self.reset()

    def reset(self) -> None:
        self._hist = deque()               # (t, block sums)
        self._since = None                 # moving time the share has been on the other side of the limit
        self._last_t = None
        self.blocked = False
        self.share = float("nan")

    def update(self, t: float, image: np.ndarray = None, speed: float = 0.0, sums: np.ndarray = None) -> bool:
        thr = self.thr
        s = block_sums(image) if sums is None else sums
        if self._hist and self._hist[-1][1].shape != s.shape:
            self._hist.clear()
        self._hist.append((t, s))
        while len(self._hist) >= 2 and t - self._hist[1][0] >= thr.cam_stuck_lag_s:
            self._hist.popleft()           # keep the newest frame at least lag old, and everything newer
        dt = 0.0 if self._last_t is None else t - self._last_t
        self._last_t = t
        old_t, old = self._hist[0]
        if speed <= thr.cam_stuck_min_speed or t - old_t < thr.cam_stuck_lag_s:
            self.share = float("nan")
            return self.blocked            # cannot judge: hold the state
        self.share = stuck_share(s, old, thr)
        over = self.share >= thr.cam_stuck_share
        if over != self.blocked:
            self._since = (self._since or 0.0) + dt
            if self._since >= thr.cam_stuck_persist_s:
                self.blocked, self._since = over, None
        else:
            self._since = None
        return self.blocked


def camera_health(image: np.ndarray, thr: Thresholds = Thresholds(), tiles=(8, 14)) -> dict:
    """image (3, H, W) uint8 -> health metrics."""
    # 4x4 block mean of the channel mean (suppresses pixel noise), from exact integer block sums divided once:
    # bit-identical in the C++ port (rcf_safety_monitor), so blocks exactly at the 20 / 250 limits cannot flip
    grey = block_sums(image) / 48.0
    h, w = grey.shape
    th, tw = h // tiles[0], w // tiles[1]
    t = grey[:th * tiles[0], :tw * tiles[1]].reshape(tiles[0], th, tiles[1], tw)
    tile_std = t.std(axis=(1, 3))
    lap = grey[1:-1, 1:-1] * 4 - grey[:-2, 1:-1] - grey[2:, 1:-1] - grey[1:-1, :-2] - grey[1:-1, 2:]
    return {"std": float(grey.std()), "mean": float(grey.mean()),
            "dark_frac": float((grey < 20).mean()), "saturated_frac": float((grey > 250).mean()),
            "featureless_frac": float((tile_std < thr.cam_tile_std).mean()),
            "sharpness": float(lap.var())}


def radar_health(radar: np.ndarray) -> dict:
    return {"points": int(len(radar))}


def assess(sample: dict, thr: Thresholds = None) -> dict:
    """Per-frame health of both sensors and the mode this frame alone would ask for.

    Optional sample keys: "frozen" (the image did not change against the previous frame: camera lost) and
    "radar_stream_lost" (the radar stream watchdog has fired: radar lost whatever the point count) and
    "blocked" (TemporalBlockage flag: reason cam_blocked, mode DEGRADED) and "ego_inconsistent" (radar_health_node:
    CAN and radar ego speed disagree, REQ_SYS_008 -> reason ego_inconsistent, mode DEGRADED)."""
    thr = thr or DEFAULT_THRESHOLDS
    cam = camera_health(sample["image"], thr) if "image" in sample else None
    rad = radar_health(sample["radar"])
    cam_lost = cam is None or cam["std"] < thr.cam_lost_std or bool(sample.get("frozen", False))
    reasons = []
    if not cam_lost:
        if cam["featureless_frac"] > thr.cam_featureless_frac:
            reasons.append("cam_featureless")
        if cam["dark_frac"] > thr.cam_dark_frac:
            reasons.append("cam_dark")
        if cam["saturated_frac"] > thr.cam_saturated_frac:
            reasons.append("cam_saturated")
        if cam["sharpness"] < thr.cam_sharpness:
            reasons.append("cam_blur")
        if sample.get("blocked", False):
            reasons.append("cam_blocked")
    if sample.get("ego_inconsistent", False):   # ego motion not trustworthy: no autonomous braking (v1.1)
        reasons.append("ego_inconsistent")
    radar_lost = rad["points"] <= thr.radar_lost_points or bool(sample.get("radar_stream_lost", False))
    if cam_lost and radar_lost:
        mode = UNAVAILABLE
    elif cam_lost:
        mode = FALLBACK_RADAR
    elif radar_lost:
        mode = FALLBACK_CAMERA
    else:
        mode = DEGRADED if reasons else NOMINAL
    return {"mode": mode, "camera_lost": cam_lost, "radar_lost": radar_lost, "reasons": reasons,
            "camera": cam, "radar": rad}


@dataclass
class ModeStateMachine:
    """Debounces per-frame modes: fallback after `enter_frames` lost frames, recovery after
    `exit_frames` healthy frames. A stream watchdog (camera_stream_lost / radar_stream_lost) enters the
    fallback at once. Returns the active mode for each step."""
    enter_frames: int = 2
    exit_frames: int = 5
    mode: str = NOMINAL
    _lost_cam: int = 0
    _lost_rad: int = 0
    _healthy: int = 0
    history: list = field(default_factory=list)

    def step(self, frame: dict, camera_stream_lost: bool = False, radar_stream_lost: bool = False,
             unavailable: bool = False) -> str:
        """unavailable: outside the ODD or ego motion lost (REQ_SYS_016) -> UNAVAILABLE at once."""
        cam_lost = frame["camera_lost"] or camera_stream_lost
        rad_lost = frame["radar_lost"] or radar_stream_lost
        self._lost_cam = (max(self._lost_cam + 1, self.enter_frames) if camera_stream_lost
                          else self._lost_cam + 1 if cam_lost else 0)
        self._lost_rad = (max(self._lost_rad + 1, self.enter_frames) if radar_stream_lost
                          else self._lost_rad + 1 if rad_lost else 0)
        cam_out, rad_out = self._lost_cam >= self.enter_frames, self._lost_rad >= self.enter_frames
        if unavailable or (cam_out and rad_out):
            target = UNAVAILABLE
        elif cam_out:
            target = FALLBACK_RADAR
        elif rad_out:
            target = FALLBACK_CAMERA
        else:
            target = frame["mode"] if frame["mode"] in (NOMINAL, DEGRADED) else self.mode
        if self.mode in (FALLBACK_RADAR, FALLBACK_CAMERA, UNAVAILABLE) and target in (NOMINAL, DEGRADED):
            self._healthy = self._healthy + 1 if not (cam_lost or rad_lost) else 0
            if self._healthy < self.exit_frames:
                target = self.mode   # hold the fallback until the sensor has been healthy long enough
        else:
            self._healthy = 0
        self.mode = target
        self.history.append(target)
        return target


class OddCheck:
    """Ego speed above the ODD limit, with hysteresis (REQ_SYS_016). update(speed) -> over_speed flag."""

    def __init__(self, thr: Thresholds = None):
        self.thr = thr or DEFAULT_THRESHOLDS
        self.over = False

    def update(self, speed: float) -> bool:
        t = self.thr
        self.over = speed > (t.odd_max_speed - t.odd_speed_hysteresis if self.over else t.odd_max_speed)
        return self.over


def model_for_mode(mode: str):
    """Which perception path serves a mode (None = no output)."""
    return {NOMINAL: "fusion", DEGRADED: "fusion", FALLBACK_RADAR: "radar",
            FALLBACK_CAMERA: "camera", UNAVAILABLE: None}[mode]
