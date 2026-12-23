"""Build unified cache records (see sample_cache.py) from nuScenes keyframes."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import LidarPointCloud
from PIL import Image

from rcf.data.front_zone import CLASS_GROUPS, class_group
from rcf.data.nuscenes_front import RADAR_FIELDS, _calibration, _ego_pose, apply_transform, load_front_sample
from rcf.data.radar_accum import accumulate, load_radar_sweeps
from rcf.data.sample_cache import CACHE_VERSION, CacheRecord, project_to_image, sparse_depth_nearest

BOX_KEEP_RANGE_M = 60.0     # keep labels a bit beyond the 50 m zone for training context
BOX_KEEP_HALF_FOV_DEG = 45.0
_F = {name: i for i, name in enumerate(RADAR_FIELDS)}


def build_record(nusc: NuScenes, sample_token: str, split: str, image_scale: float = 0.5,
                 radar_scans: int = 5, jpeg_quality: int = 90) -> CacheRecord:
    s = load_front_sample(nusc, sample_token)
    sample = nusc.get("sample", sample_token)
    ego_cam_from_world = np.linalg.inv(s.world_from_ego_cam)

    # --- camera image (resized) and matching intrinsics
    img = Image.open(s.image_path).convert("RGB")
    width, height = round(img.width * image_scale), round(img.height * image_scale)
    buf = io.BytesIO()
    img.resize((width, height), Image.BILINEAR).save(buf, format="JPEG", quality=jpeg_quality)
    K = s.cam_intrinsic.astype(np.float64)
    K[:2] *= image_scale

    # --- radar: several scans, ego-motion + Doppler compensated, velocity rotated into ego frame
    sweeps = load_radar_sweeps(nusc, sample_token, radar_scans)
    xyz, age = accumulate(sweeps, s.world_from_ego_cam, s.cam_timestamp_us, mode="ego+velocity")
    raw = np.vstack([sw.points for sw in sweeps]) if sweeps else np.zeros((0, len(RADAR_FIELDS)))
    rot = [(ego_cam_from_world @ sw.world_from_ego @ sw.ego_from_radar)[:3, :3] for sw in sweeps]
    v_radar = np.column_stack([raw[:, _F["vx_comp"]], raw[:, _F["vy_comp"]], np.zeros(len(raw))])
    counts = [len(sw.points) for sw in sweeps]
    v_ego = np.vstack([v @ R.T for v, R in zip(np.split(v_radar, np.cumsum(counts)[:-1]), rot)]) if sweeps \
        else np.zeros((0, 3))
    radar = np.column_stack([xyz, raw[:, _F["rcs"]], v_ego[:, 0], v_ego[:, 1], age, raw[:, _F["dyn_prop"]]])

    # --- labels: project classes only, inside a forward region, velocity in ego frame
    boxes, labels, lidar_pts, radar_pts = [], [], [], []
    R_ego_world = ego_cam_from_world[:3, :3]
    for box in s.boxes_ego:
        group = class_group(box.name)
        x, y = box.center[:2]
        if group is None or x <= 0 or np.hypot(x, y) > BOX_KEEP_RANGE_M \
                or abs(np.degrees(np.arctan2(y, x))) > BOX_KEEP_HALF_FOV_DEG:
            continue
        ann = nusc.get("sample_annotation", box.token)
        vel = R_ego_world @ np.nan_to_num(nusc.box_velocity(box.token))
        boxes.append([*box.center, *box.wlh, box.orientation.yaw_pitch_roll[0], vel[0], vel[1]])
        labels.append(CLASS_GROUPS.index(group))
        lidar_pts.append(ann["num_lidar_pts"])
        radar_pts.append(ann["num_radar_pts"])

    # --- sparse depth from the lidar keyframe, projected into the resized image
    lidar_sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    lidar_path = Path(nusc.dataroot) / lidar_sd["filename"]
    depth_uv, depth_m = np.zeros((0, 2), np.uint16), np.zeros(0, np.float16)
    if lidar_path.exists():
        ego_from_lidar, _ = _calibration(nusc, lidar_sd)
        world_from_ego_lidar, _ = _ego_pose(nusc, lidar_sd)
        cam_from_lidar = np.linalg.inv(s.ego_from_cam) @ ego_cam_from_world @ world_from_ego_lidar @ ego_from_lidar
        pts = LidarPointCloud.from_file(str(lidar_path)).points[:3].T
        uv, d = project_to_image(apply_transform(cam_from_lidar, pts), K, width, height)
        depth_uv, depth_m = sparse_depth_nearest(uv, d)

    arrays = {
        "cam_intrinsic": K.astype(np.float32),
        "ego_from_cam": s.ego_from_cam.astype(np.float32),
        "radar": radar.astype(np.float32),
        "boxes": np.array(boxes, np.float32).reshape(-1, 9),
        "labels": np.array(labels, np.int8),
        "box_lidar_pts": np.array(lidar_pts, np.int32),
        "box_radar_pts": np.array(radar_pts, np.int32),
        "depth_uv": depth_uv,
        "depth_m": depth_m,
    }
    meta = {"token": sample_token, "scene": s.scene_name, "split": split, "cache_version": CACHE_VERSION,
            "cam_timestamp_us": s.cam_timestamp_us, "radar_scans": len(sweeps), "image_size": [width, height]}
    return CacheRecord(sample_token, buf.getvalue(), arrays, meta)
