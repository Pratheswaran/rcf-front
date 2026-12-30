"""CARLA -> production interface conversions, pure numpy (no ROS), so they can be unit-tested.

ADR-0016 (mapping), ADR-0017 (road-return filter), ADR-0018 (radar velocity correction).
Input radar points are CARLA native ROS 2 PointCloud2 columns x y z velocity (radar frame, ROS axes:
x forward, y left, z up; velocity radial, relative, negative = closing, reported tick/sensor_tick too large).
Output columns match the nuScenes MCAP export (rcf.data.mcap_export.RADAR_CLOUD_FIELDS).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

RADAR_CLOUD_FIELDS = ("x", "y", "z", "rcs", "vx", "vy", "vx_comp", "vy_comp", "dyn_prop")
DYN_MOVING, DYN_STATIONARY, DYN_ONCOMING = 0, 1, 2


@dataclass(frozen=True)
class RadarConfig:
    mount_xyz: tuple = (3.412, 0.0, 0.50)   # base_link -> radar_front (nuScenes RADAR_FRONT)
    mount_yaw_deg: float = 0.2
    sim_dt: float = 0.05                    # simulation tick (s)
    sensor_tick: float = 0.1                # radar sensor_tick (s)
    ground_cut_m: float = 0.2               # ADR-0017
    absurd_mps: float = 100.0               # ADR-0018
    rcs_dbsm: float = 6.5                   # ADR-0016 rule 4
    stationary_mps: float = 1.0             # ADR-0016 rule 5

    @property
    def velocity_scale(self) -> float:
        return self.sim_dt / self.sensor_tick


def camera_matrix(width: int, height: int, hfov_deg: float) -> np.ndarray:
    """Pinhole K of a CARLA camera from its horizontal field of view (CARLA's camera_info is wrong)."""
    f = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]])


def bgra_to_rgb(buf: bytes, width: int, height: int, step: int) -> np.ndarray:
    """CARLA bgra8 image buffer -> (H, W, 3) uint8 RGB."""
    a = np.frombuffer(buf, np.uint8).reshape(height, step)[:, : width * 4].reshape(height, width, 4)
    return np.ascontiguousarray(a[:, :, 2::-1])


def convert_radar(points: np.ndarray, ego_vx: float, ego_vy: float, ego_wz: float,
                  cfg: RadarConfig = RadarConfig()):
    """Convert one CARLA radar scan.

    points: (N, >=4) columns x y z velocity. ego_vx/ego_vy: base_link (rear-axle) velocity, ego_wz: yaw rate,
    from /vehicle/twist (what a radar ECU receives over CAN).
    Returns (columns dict in RADAR_CLOUD_FIELDS order, radar frame; stats dict).
    """
    P = np.asarray(points, dtype=np.float64).reshape(-1, max(4, np.asarray(points).shape[-1] if len(points) else 4))
    stats = {"in": int(len(P)), "absurd": 0, "ground": 0, "out": 0}
    if len(P) == 0:
        return {k: np.zeros(0) for k in RADAR_CLOUD_FIELDS}, stats
    v = P[:, 3] * cfg.velocity_scale
    absurd = np.abs(v) > cfg.absurd_mps
    ground = (cfg.mount_xyz[2] + P[:, 2]) < cfg.ground_cut_m    # yaw-only mount: height above base_link
    keep = ~absurd & ~ground
    stats["absurd"], stats["ground"] = int(absurd.sum()), int((ground & ~absurd).sum())
    P, v = P[keep], v[keep]
    stats["out"] = int(len(P))
    rng = np.maximum(np.linalg.norm(P[:, :3], axis=1), 1e-6)
    u = P[:, :3] / rng[:, None]
    # sensor velocity: base_link velocity + lever arm (w x r), rotated into the radar frame
    vsb = np.array([ego_vx - ego_wz * cfg.mount_xyz[1], ego_vy + ego_wz * cfg.mount_xyz[0]])
    c, s = math.cos(math.radians(cfg.mount_yaw_deg)), math.sin(math.radians(cfg.mount_yaw_deg))
    vsr = np.array([c * vsb[0] + s * vsb[1], -s * vsb[0] + c * vsb[1], 0.0])
    v_comp = v + u @ vsr                       # radial velocity over ground (0 for a static target)
    dyn = np.where(np.abs(v_comp) < cfg.stationary_mps, DYN_STATIONARY,
                   np.where(v_comp > 0, DYN_MOVING, DYN_ONCOMING)).astype(np.float64)
    cols = {"x": P[:, 0], "y": P[:, 1], "z": P[:, 2], "rcs": np.full(len(P), cfg.rcs_dbsm),
            "vx": v * u[:, 0], "vy": v * u[:, 1], "vx_comp": v_comp * u[:, 0], "vy_comp": v_comp * u[:, 1],
            "dyn_prop": dyn}
    return cols, stats
