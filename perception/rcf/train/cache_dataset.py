"""PyTorch dataset streaming from the sharded front-sensor cache (sequential tar reads, fast)."""
from __future__ import annotations

import io
import random
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from rcf.data.front_zone import CLASS_GROUPS
from rcf.data.sample_cache import iter_shard, list_shards
from rcf.models.bev import BevGrid, build_targets


def record_to_sample(rec, grid: BevGrid, use_image: bool = False, flip: bool = False):
    a = rec.arrays
    boxes, labels = a["boxes"].astype(np.float32), a["labels"].astype(np.int64)
    radar = a["radar"].astype(np.float32)
    valid = (a["box_lidar_pts"] + a["box_radar_pts"]) > 0  # nuScenes practice: ignore unobservable boxes
    image = K = ego = uv = None
    if use_image:
        from PIL import Image

        from rcf.models.camera_lss import IMAGE_SIZE
        img = Image.open(io.BytesIO(rec.jpeg)).convert("RGB")
        sx, sy = IMAGE_SIZE[1] / img.width, IMAGE_SIZE[0] / img.height
        img = img.resize((IMAGE_SIZE[1], IMAGE_SIZE[0]), Image.BILINEAR)
        K = a["cam_intrinsic"].astype(np.float32).copy()
        K[0] *= sx
        K[1] *= sy
        uv = a["depth_uv"].astype(np.float32) * np.array([sx, sy], np.float32)
        image = np.ascontiguousarray(np.asarray(img).transpose(2, 0, 1))   # (3, H, W) uint8
        ego = a["ego_from_cam"].astype(np.float32)
    if flip:
        from rcf.train.augment import flip_inputs
        radar, boxes, image, K, ego, uv = flip_inputs(radar, boxes, image, K, ego, uv)
    heat, ind, mask, reg = build_targets(boxes, labels, grid, len(CLASS_GROUPS), valid=valid)
    sample = {"key": rec.key, "radar": radar, "heatmap": heat, "ind": ind, "mask": mask, "reg": reg,
              "gt_boxes": boxes[valid], "gt_labels": labels[valid]}
    if use_image:
        from rcf.models.camera_lss import depth_target
        sample.update(image=image, cam_intrinsic=K, ego_from_cam=ego,
                      depth_target=depth_target(uv, a["depth_m"].astype(np.float32)))
    return sample


class CacheDataset(IterableDataset):
    """Streams one split from one or more cache folders. Shards are divided between DataLoader workers;
    for training, shard order and a shuffle buffer are randomised per epoch."""

    def __init__(self, cache_dirs: Sequence[str], split: str, grid: BevGrid = BevGrid(), shuffle: bool = False,
                 buffer_size: int = 512, seed: int = 0, limit: Optional[int] = None, use_image: bool = False,
                 flip_prob: float = 0.0, repeat: Optional[dict] = None, robust: Optional[dict] = None):
        self.shards: List[Path] = [s for d in cache_dirs for s in list_shards(Path(d))]
        self.split, self.grid, self.shuffle = split, grid, shuffle
        self.buffer_size, self.seed, self.limit, self.use_image = buffer_size, seed, limit, use_image
        self.flip_prob, self.repeat, self.robust = flip_prob, repeat or {}, robust or {}
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        rng = random.Random(self.seed + 1000 * self.epoch + wid)
        shards = list(self.shards)
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(shards)  # same order in all workers, then split
        mine = shards[wid::nw]
        limit = None if self.limit is None else max(1, self.limit // nw)
        nrng = np.random.default_rng(rng.getrandbits(32))
        buf, count = [], 0
        for shard in mine:
            for rec in iter_shard(shard, split=self.split):
                r = self.repeat.get(rec.key, 1.0)
                times = int(r) + (1 if rng.random() < r - int(r) else 0)  # repeat-factor sampling
                for _ in range(max(1, times)):
                    s = record_to_sample(rec, self.grid, self.use_image, flip=rng.random() < self.flip_prob)
                    if self.robust:
                        from rcf.train.augment import robust_augment
                        s = robust_augment(s, nrng, **self.robust)
                    if not self.shuffle:
                        yield s
                    else:
                        buf.append(s)
                        if len(buf) >= self.buffer_size:
                            yield buf.pop(rng.randrange(len(buf)))
                count += 1
                if limit is not None and count >= limit:
                    break
            if limit is not None and count >= limit:
                break
        rng.shuffle(buf)
        yield from buf


def collate(batch):
    n = max(1, max(len(b["radar"]) for b in batch))
    pts = np.zeros((len(batch), n, 8), np.float32)
    pmask = np.zeros((len(batch), n), bool)
    for i, b in enumerate(batch):
        pts[i, :len(b["radar"])] = b["radar"]
        pmask[i, :len(b["radar"])] = True
    out = {"points": torch.from_numpy(pts), "point_mask": torch.from_numpy(pmask),
           "heatmap": torch.from_numpy(np.stack([b["heatmap"] for b in batch])),
           "ind": torch.from_numpy(np.stack([b["ind"] for b in batch])),
           "mask": torch.from_numpy(np.stack([b["mask"] for b in batch])),
           "reg": torch.from_numpy(np.stack([b["reg"] for b in batch])),
           "gt_boxes": [b["gt_boxes"] for b in batch], "gt_labels": [b["gt_labels"] for b in batch],
           "keys": [b["key"] for b in batch]}
    if "image" in batch[0]:
        for k in ("image", "cam_intrinsic", "ego_from_cam", "depth_target"):
            out[k] = torch.from_numpy(np.stack([b[k] for b in batch]))
    return out
