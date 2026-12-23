"""Perception-zone and class definitions shared by data tools (see ODD and REQ_SYS_009)."""
from __future__ import annotations

import numpy as np
from nuscenes.utils.data_classes import Box

ZONE_MAX_RANGE_M = 50.0
ZONE_HALF_FOV_DEG = 32.0
RANGE_BINS_M = (0, 10, 20, 30, 40, 50)
CLASS_GROUPS = ("car", "truck_bus", "pedestrian", "cyclist")


def class_group(category_name: str) -> str | None:
    """Map a nuScenes category name to one of the project's four classes (or None)."""
    if category_name == "vehicle.car":
        return "car"
    if category_name.startswith(("vehicle.truck", "vehicle.bus")):
        return "truck_bus"
    if category_name.startswith("human.pedestrian"):
        return "pedestrian"
    if category_name in ("vehicle.bicycle", "vehicle.motorcycle"):
        return "cyclist"
    return None


def in_zone(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """True for ego-frame positions inside the forward perception zone."""
    azimuth = np.degrees(np.arctan2(y, x))
    return (x > 0) & (np.hypot(x, y) <= ZONE_MAX_RANGE_M) & (np.abs(azimuth) <= ZONE_HALF_FOV_DEG)


def points_in_box_bev(box: Box, points_xy: np.ndarray, margin_m: float = 0.5) -> np.ndarray:
    """Boolean mask of (N, 2) ego-frame points inside the box footprint (bird's-eye view).

    The radar in nuScenes has no elevation, so only the ground-plane footprint is checked.
    A small margin accounts for radar position noise.
    """
    width, length, _ = box.wlh
    yaw = box.orientation.yaw_pitch_roll[0]
    c, s = np.cos(-yaw), np.sin(-yaw)
    d = points_xy - box.center[:2]
    local_x = c * d[:, 0] - s * d[:, 1]
    local_y = s * d[:, 0] + c * d[:, 1]
    return (np.abs(local_x) <= length / 2 + margin_m) & (np.abs(local_y) <= width / 2 + margin_m)
