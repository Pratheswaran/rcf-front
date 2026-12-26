"""Multi-sweep radar accumulation: stack the last N radar scans in the ego frame at camera time.

A single radar scan has only ~60 points, so small objects (pedestrians) are often missed.
Stacking older scans adds points, but older points must be moved to "now":
- ego motion:  the car moved since the old scan  -> transform through the world frame
- target motion: the object moved since the old scan -> shift by its Doppler velocity * age

Modes:
  "none"          naive stacking: old points used as if measured now (shows why compensation matters)
  "ego"           compensate ego motion only (correct for static objects)
  "ego+velocity"  also propagate each point by its ego-motion-compensated velocity (vx_comp, vy_comp)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import RadarPointCloud

from rcf.data.nuscenes_front import RADAR, RADAR_FIELDS, _calibration, _ego_pose, apply_transform

MODES = ("none", "ego", "ego+velocity")
_VX, _VY = RADAR_FIELDS.index("vx_comp"), RADAR_FIELDS.index("vy_comp")


@dataclass
class RadarSweep:
    points: np.ndarray          # (N, 18) radar frame, columns = RADAR_FIELDS
    timestamp_us: int
    ego_from_radar: np.ndarray  # (4, 4) sensor mounting
    world_from_ego: np.ndarray  # (4, 4) ego pose at this sweep's timestamp


def load_radar_sweeps(nusc: NuScenes, sample_token: str, n_sweeps: int) -> List[RadarSweep]:
    """The keyframe radar scan of a sample plus up to n_sweeps-1 older scans, newest first."""
    sd = nusc.get("sample_data", nusc.get("sample", sample_token)["data"][RADAR])
    sweeps = []
    while sd is not None and len(sweeps) < n_sweeps:
        ego_from_radar, _ = _calibration(nusc, sd)
        world_from_ego, _ = _ego_pose(nusc, sd)
        path = Path(nusc.dataroot) / sd["filename"]
        if not path.exists():
            break  # partial download (e.g. keyframes only): use the scans that are available
        pc = RadarPointCloud.from_file(str(path))
        sweeps.append(RadarSweep(pc.points.T.astype(np.float64), sd["timestamp"], ego_from_radar, world_from_ego))
        sd = nusc.get("sample_data", sd["prev"]) if sd["prev"] else None  # stops at the scene start
    return sweeps


def accumulate(sweeps: List[RadarSweep], world_from_ego_cam: np.ndarray, cam_timestamp_us: int,
               mode: str = "ego") -> Tuple[np.ndarray, np.ndarray]:
    """Stack sweeps in the ego frame at the camera timestamp.

    Returns (xyz, age_s): (N, 3) positions and (N,) age of each point relative to the camera image
    (positive = measured before the image).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    ego_cam_from_world = np.linalg.inv(world_from_ego_cam)
    xyz_all, age_all = [], []
    for sw in sweeps:
        age = (cam_timestamp_us - sw.timestamp_us) * 1e-6
        if mode == "none":
            T = sweeps[0].ego_from_radar  # pretend every scan was taken now, from the same pose
        else:
            T = ego_cam_from_world @ sw.world_from_ego @ sw.ego_from_radar
        xyz = apply_transform(T, sw.points[:, :3])
        if mode == "ego+velocity":
            v_radar = np.column_stack([sw.points[:, _VX], sw.points[:, _VY], np.zeros(len(sw.points))])
            xyz = xyz + (v_radar @ T[:3, :3].T) * age  # rotate velocity into the target frame
        xyz_all.append(xyz)
        age_all.append(np.full(len(xyz), age))
    if not xyz_all:
        return np.zeros((0, 3)), np.zeros(0)
    return np.vstack(xyz_all), np.concatenate(age_all)
