"""Calibrated uncertainty for detections (Week 7): split-conformal intervals and score calibration.

Built by tools/eval/conformal_calibration.py and stored as JSON, so the same table can be loaded by the
Python prototype now and by the C++ perception node later:

* position interval   radius r (m) such that, for detections that match a real object (within 4 m),
                      the true centre lies within r of the predicted centre with >= 1 - alpha probability,
                      per class and range bin (Mondrian split-conformal)
* velocity interval   same, for the error of the predicted velocity vector (m/s)
* calibrated score    isotonic map from the raw heatmap score to the probability that the detection is
                      a real object (true positive within 2 m), per class

Usage:
    table = ConformalTable.load("perception/rcf/uncertainty/conformal_runD.json")
    r = table.position_radius("pedestrian", range_m=22.0)
    p = table.calibrated_score("pedestrian", 0.41)
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

RANGE_BINS = (0.0, 15.0, 30.0, 50.0)


def range_bin(range_m: float, edges=RANGE_BINS) -> int:
    """Index of the range bin (the last bin also takes ranges beyond its upper edge)."""
    for i in range(len(edges) - 1):
        if range_m < edges[i + 1]:
            return i
    return len(edges) - 2


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Split-conformal quantile: the ceil((n+1)(1-alpha))-th smallest calibration score (inf if n too small)."""
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    k = math.ceil((n + 1) * (1 - alpha))
    return float(s[k - 1]) if 1 <= k <= n else float("inf")


def isotonic_knots(scores: np.ndarray, labels: np.ndarray, n_knots: int = 50):
    """Fit an increasing map score -> P(true positive); return (x, y) knots for np.interp."""
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(scores, labels)
    x = np.unique(np.quantile(scores, np.linspace(0, 1, n_knots)))
    return x.tolist(), iso.predict(x).tolist()


def expected_calibration_error(prob: np.ndarray, labels: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(prob, edges) - 1, 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(prob[m].mean() - labels[m].mean())
    return float(ece)


@dataclass
class ConformalTable:
    alpha: float
    range_bins: List[float]
    position: Dict[str, List[float]]      # class -> radius per range bin (m)
    velocity: Dict[str, List[float]]      # class -> radius per range bin (m/s)
    score_knots: Dict[str, List[List[float]]]   # class -> [x, y]
    meta: dict

    @classmethod
    def load(cls, path) -> "ConformalTable":
        d = json.loads(Path(path).read_text())
        return cls(d["alpha"], d["range_bins"], d["position"], d["velocity"], d["score_knots"], d.get("meta", {}))

    def save(self, path) -> None:
        Path(path).write_text(json.dumps({"alpha": self.alpha, "range_bins": self.range_bins,
                                          "position": self.position, "velocity": self.velocity,
                                          "score_knots": self.score_knots, "meta": self.meta}, indent=2))

    def position_radius(self, cls_name: str, range_m: float) -> float:
        return self.position[cls_name][range_bin(range_m, self.range_bins)]

    def velocity_radius(self, cls_name: str, range_m: float) -> float:
        return self.velocity[cls_name][range_bin(range_m, self.range_bins)]

    def calibrated_score(self, cls_name: str, score: float) -> float:
        x, y = self.score_knots[cls_name]
        return float(np.interp(score, x, y))
