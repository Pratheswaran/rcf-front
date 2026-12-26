"""PyTorch dataset streaming from the sharded front-sensor cache (sequential tar reads, fast)."""
from __future__ import annotations

import random
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from rcf.data.front_zone import CLASS_GROUPS
from rcf.data.sample_cache import iter_shard, list_shards
from rcf.models.bev import BevGrid, build_targets


def record_to_sample(rec, grid: BevGrid, use_image: bool = False):
    a = rec.arrays
    boxes, labels = a["boxes"], a["labels"].astype(np.int64)
    valid = (a["box_lidar_pts"] + a["box_radar_pts"]) > 0  # nuScenes practice: ignore unobservable boxes
    heat, ind, mask, reg = build_targets(boxes, labels, grid, len(CLASS_GROUPS), valid=valid)
    sample = {"key": rec.key, "radar": a["radar"].astype(np.float32), "heatmap": heat, "ind": ind,
              "mask": mask, "reg": reg, "gt_boxes": boxes[valid], "gt_labels": labels[valid]}
    if use_image:
        sample["image"] = rec.image()
        sample["cam_intrinsic"] = a["cam_intrinsic"]
        sample["ego_from_cam"] = a["ego_from_cam"]
    return sample


class CacheDataset(IterableDataset):
    """Streams one split from one or more cache folders. Shards are divided between DataLoader workers;
    for training, shard order and a shuffle buffer are randomised per epoch."""

    def __init__(self, cache_dirs: Sequence[str], split: str, grid: BevGrid = BevGrid(), shuffle: bool = False,
                 buffer_size: int = 512, seed: int = 0, limit: Optional[int] = None, use_image: bool = False):
        self.shards: List[Path] = [s for d in cache_dirs for s in list_shards(Path(d))]
        self.split, self.grid, self.shuffle = split, grid, shuffle
        self.buffer_size, self.seed, self.limit, self.use_image = buffer_size, seed, limit, use_image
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
        buf, count = [], 0
        for shard in mine:
            for rec in iter_shard(shard, split=self.split):
                s = record_to_sample(rec, self.grid, self.use_image)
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
    return out
