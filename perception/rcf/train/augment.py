"""Training augmentation and class-balanced sampling.

Horizontal flip: mirror the whole scene left-right (ego y -> -y). The image is flipped, the camera
intrinsics/extrinsics are mirrored consistently, and radar points, boxes (y, yaw, vy) and lidar depth
pixels follow, so 3D geometry stays exact.
Repeat-factor sampling (LVIS-style): samples containing rare classes (cyclists, trucks) are repeated
r = max(1, sqrt(t / f)) times per epoch, where f is the fraction of training samples containing the class.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable

import numpy as np

MIRROR_EGO = np.diag([1.0, -1.0, 1.0, 1.0]).astype(np.float32)   # y -> -y in the ego frame
MIRROR_CAM = np.diag([-1.0, 1.0, 1.0, 1.0]).astype(np.float32)   # x -> -x in the camera frame (image flip)


def flip_inputs(radar, boxes, image=None, K=None, ego_from_cam=None, depth_uv=None):
    """Left-right mirror of raw sample inputs (before targets are built). Returns new arrays.

    radar (N, 8): x y z rcs vx vy age dyn; boxes (M, 9): x y z w l h yaw vx vy; image (3, H, W) uint8;
    K (3, 3) for that image; ego_from_cam (4, 4); depth_uv (P, 2) pixel coordinates in that image.
    """
    radar = radar.copy()
    radar[:, 1] *= -1
    radar[:, 5] *= -1
    boxes = boxes.copy()
    boxes[:, 1] *= -1
    boxes[:, 6] *= -1
    boxes[:, 8] *= -1
    if image is None:
        return radar, boxes, None, None, None, None
    w = image.shape[-1]
    image = np.ascontiguousarray(image[..., ::-1])
    K = K.copy()
    K[0, 2] = (w - 1) - K[0, 2]
    ego_from_cam = (MIRROR_EGO @ ego_from_cam @ MIRROR_CAM).astype(np.float32)
    depth_uv = depth_uv.copy()
    depth_uv[:, 0] = (w - 1) - depth_uv[:, 0]
    return radar, boxes, image, K, ego_from_cam, depth_uv


def repeat_factors(label_sets: Dict[str, Iterable[int]], num_classes: int, threshold: float = 0.3) -> Dict[str, float]:
    """label_sets: sample key -> class indices present. Returns sample key -> repeat factor (>= 1)."""
    n = max(1, len(label_sets))
    present = np.zeros(num_classes)
    for labels in label_sets.values():
        for c in set(int(x) for x in labels):
            present[c] += 1
    freq = present / n
    cls_r = [max(1.0, math.sqrt(threshold / f)) if f > 0 else 1.0 for f in freq]
    return {k: max([1.0] + [cls_r[int(c)] for c in set(labels)]) for k, labels in label_sets.items()}


def robust_augment(sample: dict, rng, cam_drop: float = 0.0, radar_drop: float = 0.0, corrupt: float = 0.0):
    """Degradation-aware training (Week 6): modality dropout + random corruptions from rcf.corruptions.

    cam_drop    probability of a lost camera frame (black image, no depth supervision)
    radar_drop  probability of no radar data
    corrupt     probability of one random non-binary corruption at a random severity 1-5
    At most one sensor is dropped per sample, so every sample still has something to learn from.
    """
    from rcf.corruptions import CORRUPTIONS, apply
    has_cam = "image" in sample
    u = rng.random()
    if has_cam and u < cam_drop:
        out = apply(sample, "cam_frame_loss", 1, rng)
        out["depth_target"] = np.full_like(sample["depth_target"], -1)
        return out
    if u < cam_drop + radar_drop:
        return apply(sample, "rad_loss", 1, rng)
    if rng.random() < corrupt:
        names = [n for n, c in CORRUPTIONS.items() if not c.binary and (has_cam or c.sensor == "radar")]
        return apply(sample, names[rng.integers(len(names))], int(rng.integers(1, 6)), rng)
    return sample
