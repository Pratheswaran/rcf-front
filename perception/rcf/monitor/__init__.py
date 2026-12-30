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
"""
from __future__ import annotations

import json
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


THRESHOLDS_FILE = Path(__file__).with_name("thresholds.json")   # written by tools/eval/calibrate_monitor.py


def load_thresholds(path: Path = THRESHOLDS_FILE) -> Thresholds:
    """Calibrated thresholds if the calibration file exists, else the provisional defaults."""
    if not Path(path).exists():
        return Thresholds()
    d = json.loads(Path(path).read_text())
    return Thresholds(**{f.name: d[f.name] for f in fields(Thresholds) if f.name in d})


DEFAULT_THRESHOLDS = load_thresholds()


def camera_health(image: np.ndarray, thr: Thresholds = Thresholds(), tiles=(8, 14)) -> dict:
    """image (3, H, W) uint8 -> health metrics."""
    # 4x4 block mean of the channel mean (suppresses pixel noise), from exact integer block sums divided once:
    # bit-identical in the C++ port (rcf_safety_monitor), so blocks exactly at the 20 / 250 limits cannot flip
    g = image.astype(np.int64).sum(axis=0)
    H, W = (g.shape[0] // 4) * 4, (g.shape[1] // 4) * 4
    grey = g[:H, :W].reshape(H // 4, 4, W // 4, 4).sum(axis=(1, 3)) / 48.0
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
    """Per-frame health of both sensors and the mode this frame alone would ask for."""
    thr = thr or DEFAULT_THRESHOLDS
    cam = camera_health(sample["image"], thr) if "image" in sample else None
    rad = radar_health(sample["radar"])
    cam_lost = cam is None or cam["std"] < thr.cam_lost_std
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
    radar_lost = rad["points"] <= thr.radar_lost_points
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
    `exit_frames` healthy frames. Returns the active mode for each frame."""
    enter_frames: int = 2
    exit_frames: int = 5
    mode: str = NOMINAL
    _lost_cam: int = 0
    _lost_rad: int = 0
    _healthy: int = 0
    history: list = field(default_factory=list)

    def step(self, frame: dict) -> str:
        self._lost_cam = self._lost_cam + 1 if frame["camera_lost"] else 0
        self._lost_rad = self._lost_rad + 1 if frame["radar_lost"] else 0
        cam_out, rad_out = self._lost_cam >= self.enter_frames, self._lost_rad >= self.enter_frames
        if cam_out and rad_out:
            target = UNAVAILABLE
        elif cam_out:
            target = FALLBACK_RADAR
        elif rad_out:
            target = FALLBACK_CAMERA
        else:
            target = frame["mode"] if frame["mode"] in (NOMINAL, DEGRADED) else self.mode
        if self.mode in (FALLBACK_RADAR, FALLBACK_CAMERA, UNAVAILABLE) and target in (NOMINAL, DEGRADED):
            self._healthy = self._healthy + 1 if not (frame["camera_lost"] or frame["radar_lost"]) else 0
            if self._healthy < self.exit_frames:
                target = self.mode   # hold the fallback until the sensor has been healthy long enough
        else:
            self._healthy = 0
        self.mode = target
        self.history.append(target)
        return target


def model_for_mode(mode: str):
    """Which perception path serves a mode (None = no output)."""
    return {NOMINAL: "fusion", DEGRADED: "fusion", FALLBACK_RADAR: "radar",
            FALLBACK_CAMERA: "camera", UNAVAILABLE: None}[mode]
