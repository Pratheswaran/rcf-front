"""Radar input features for the fusion model, for any reference time (training cache recipe + causal selection).

The model's radar input is (N, 8): x y z rcs vx vy age dyn_prop, built from up to 5 radar scans:
every point moved into the ego frame at the reference time (ego motion through the world frame +
Doppler propagation), the compensated velocity rotated into that frame, age = seconds before the
reference. This is exactly the recipe of rcf.data.nuscenes_cache.build_record (verified: rebuilt == cache,
tools/eval/radar_skew.py), factored out so the C++ port (rcf_radar_preproc radar_features) has one reference.

select_causal picks what a live node can use: the newest scan at or before the reference time and the
older ones behind it (the nuScenes keyframe scan is ~36 ms AFTER the image in 98% of frames).
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np

from rcf.data.nuscenes_front import RADAR_FIELDS
from rcf.data.radar_accum import RadarSweep, accumulate

COLUMNS = ("x", "y", "z", "rcs", "vx", "vy", "age", "dyn_prop")
_F = {n: i for i, n in enumerate(RADAR_FIELDS)}


def select_causal(timestamps_newest_first: Sequence[int], ref_us: int, max_scans: int = 5) -> List[int]:
    """Indices of the newest scan with timestamp <= ref_us and up to max_scans - 1 older ones (empty if none)."""
    for i, t in enumerate(timestamps_newest_first):
        if t <= ref_us:
            return list(range(i, min(i + max_scans, len(timestamps_newest_first))))
    return []


def build_radar_features(sweeps: List[RadarSweep], world_from_ref: np.ndarray, ref_us: int) -> np.ndarray:
    """(N, 8) float32 features of the given scans (newest first) in the ego frame at ref_us."""
    if not sweeps:
        return np.zeros((0, 8), np.float32)
    xyz, age = accumulate(sweeps, world_from_ref, ref_us, mode="ego+velocity")
    ref_from_world = np.linalg.inv(world_from_ref)
    raw = np.vstack([sw.points for sw in sweeps])
    rot = [(ref_from_world @ sw.world_from_ego @ sw.ego_from_radar)[:3, :3] for sw in sweeps]
    v_radar = np.column_stack([raw[:, _F["vx_comp"]], raw[:, _F["vy_comp"]], np.zeros(len(raw))])
    counts = [len(sw.points) for sw in sweeps]
    v_ego = np.vstack([v @ R.T for v, R in zip(np.split(v_radar, np.cumsum(counts)[:-1]), rot)])
    return np.column_stack([xyz, raw[:, _F["rcs"]], v_ego[:, 0], v_ego[:, 1], age,
                            raw[:, _F["dyn_prop"]]]).astype(np.float32)
