"""Front-sensor access layer for nuScenes: CAM_FRONT + RADAR_FRONT.

Frames used here (all 4x4 homogeneous transforms are named target_from_source):
- sensor frames: camera (z forward), radar (x forward, y left)
- ego frame: vehicle body at a given timestamp (x forward, y left, z up)
- world frame: the dataset's global map frame
Radar and camera are not hardware-synchronized in nuScenes, so every sensor
keeps its own ego pose and points are moved between timestamps via the world frame.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, List

import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import Box, RadarPointCloud
from nuscenes.utils.geometry_utils import transform_matrix, view_points
from pyquaternion import Quaternion

CAMERA = "CAM_FRONT"
RADAR = "RADAR_FRONT"
RADAR_FIELDS = (
    "x", "y", "z", "dyn_prop", "id", "rcs", "vx", "vy", "vx_comp", "vy_comp",
    "is_quality_valid", "ambig_state", "x_rms", "y_rms", "invalid_state",
    "pdh0", "vx_rms", "vy_rms",
)
IMAGE_WIDTH, IMAGE_HEIGHT = 1600, 900


@dataclass
class FrontSample:
    """One synchronized front-sensor sample with calibration, poses and labels."""

    sample_token: str
    scene_name: str
    cam_timestamp_us: int
    radar_timestamp_us: int
    image_path: Path
    cam_intrinsic: np.ndarray        # (3, 3)
    ego_from_cam: np.ndarray         # (4, 4) camera -> ego
    ego_from_radar: np.ndarray       # (4, 4) radar -> ego
    world_from_ego_cam: np.ndarray   # (4, 4) ego pose at the camera timestamp
    world_from_ego_radar: np.ndarray # (4, 4) ego pose at the radar timestamp
    radar_points: np.ndarray         # (N, 18) radar frame, columns = RADAR_FIELDS
    boxes_ego: List[Box] = field(default_factory=list)  # labels, ego frame at camera time

    @property
    def radar_lag_s(self) -> float:
        """How much older the radar scan is than the camera image (seconds)."""
        return (self.cam_timestamp_us - self.radar_timestamp_us) * 1e-6

    def radar_field(self, name: str) -> np.ndarray:
        return self.radar_points[:, RADAR_FIELDS.index(name)]


def apply_transform(T: np.ndarray, points_xyz: np.ndarray) -> np.ndarray:
    """Apply a 4x4 transform to (N, 3) points."""
    homogeneous = np.hstack([points_xyz, np.ones((points_xyz.shape[0], 1))])
    return (homogeneous @ T.T)[:, :3]


def _calibration(nusc: NuScenes, sample_data: dict):
    cs = nusc.get("calibrated_sensor", sample_data["calibrated_sensor_token"])
    return transform_matrix(cs["translation"], Quaternion(cs["rotation"])), cs


def _ego_pose(nusc: NuScenes, sample_data: dict):
    pose = nusc.get("ego_pose", sample_data["ego_pose_token"])
    return transform_matrix(pose["translation"], Quaternion(pose["rotation"])), pose


def load_front_sample(nusc: NuScenes, sample_token: str) -> FrontSample:
    """Load the front camera, front radar, calibration, poses and labels of one sample."""
    sample = nusc.get("sample", sample_token)
    scene = nusc.get("scene", sample["scene_token"])
    cam_sd = nusc.get("sample_data", sample["data"][CAMERA])
    radar_sd = nusc.get("sample_data", sample["data"][RADAR])

    ego_from_cam, cam_cs = _calibration(nusc, cam_sd)
    ego_from_radar, _ = _calibration(nusc, radar_sd)
    world_from_ego_cam, cam_pose = _ego_pose(nusc, cam_sd)
    world_from_ego_radar, _ = _ego_pose(nusc, radar_sd)

    radar = RadarPointCloud.from_file(str(Path(nusc.dataroot) / radar_sd["filename"]))

    boxes = []
    for box in nusc.get_boxes(cam_sd["token"]):  # global frame, interpolated to camera time
        box.translate(-np.array(cam_pose["translation"]))
        box.rotate(Quaternion(cam_pose["rotation"]).inverse)
        boxes.append(box)

    return FrontSample(
        sample_token=sample_token,
        scene_name=scene["name"],
        cam_timestamp_us=cam_sd["timestamp"],
        radar_timestamp_us=radar_sd["timestamp"],
        image_path=Path(nusc.dataroot) / cam_sd["filename"],
        cam_intrinsic=np.array(cam_cs["camera_intrinsic"]),
        ego_from_cam=ego_from_cam,
        ego_from_radar=ego_from_radar,
        world_from_ego_cam=world_from_ego_cam,
        world_from_ego_radar=world_from_ego_radar,
        radar_points=radar.points.T.astype(np.float64),
        boxes_ego=boxes,
    )


def iter_scene_samples(nusc: NuScenes, scene_name: str) -> Iterator[str]:
    """Yield the sample tokens of a scene in time order."""
    scene = next(s for s in nusc.scene if s["name"] == scene_name)
    token = scene["first_sample_token"]
    while token:
        yield token
        token = nusc.get("sample", token)["next"]


def ego_cam_from_radar(sample: FrontSample) -> np.ndarray:
    """Radar frame -> ego frame at the CAMERA timestamp (compensates the radar lag)."""
    return np.linalg.inv(sample.world_from_ego_cam) @ sample.world_from_ego_radar @ sample.ego_from_radar


def radar_in_ego(sample: FrontSample) -> np.ndarray:
    """(N, 3) radar points in the ego frame at the camera timestamp."""
    return apply_transform(ego_cam_from_radar(sample), sample.radar_points[:, :3])


def project_radar_to_image(sample: FrontSample, min_depth: float = 1.0):
    """Project radar points into the front camera image.

    Returns (uv, depth, keep): uv is (M, 2) pixel coordinates, depth is (M,) metres
    along the camera axis, keep is the (N,) boolean mask of points that are in front
    of the camera and inside the image.
    """
    cam_from_radar = np.linalg.inv(sample.ego_from_cam) @ ego_cam_from_radar(sample)
    pts_cam = apply_transform(cam_from_radar, sample.radar_points[:, :3])
    depth = pts_cam[:, 2]
    uv = view_points(pts_cam.T, sample.cam_intrinsic, normalize=True)[:2].T
    keep = (
        (depth > min_depth)
        & (uv[:, 0] >= 0) & (uv[:, 0] < IMAGE_WIDTH)
        & (uv[:, 1] >= 0) & (uv[:, 1] < IMAGE_HEIGHT)
    )
    return uv[keep], depth[keep], keep
