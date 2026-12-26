"""Unified front-sensor sample format and sharded cache.

Each labelled keyframe becomes one cache record, prepared once so training never repeats the work:
  image.jpg   front camera, resized (default 800x450), JPEG
  data.npz    arrays below (all in the ego frame at the CAMERA timestamp, x forward, y left, z up)

  cam_intrinsic   (3, 3)  float32  intrinsics of the resized image
  ego_from_cam    (4, 4)  float32
  radar           (N, 8)  float32  x, y, z, rcs, vx, vy, age_s, dyn_prop
                                   5 scans, ego-motion + Doppler compensated; vx, vy rotated into ego frame
  boxes           (M, 9)  float32  x, y, z, w, l, h, yaw, vx, vy (labels; velocity in ego frame)
  labels          (M,)    int8     index into CLASS_GROUPS
  box_lidar_pts   (M,)    int32    lidar points inside each box (0 = barely observable)
  box_radar_pts   (M,)    int32    radar points inside each box (dataset count)
  depth_uv        (K, 2)  uint16   pixel coordinates of lidar points in the resized image
  depth_m         (K,)    float16  their depth along the camera axis (sparse depth target)
  meta            JSON string: token, scene, split, timestamps, cache version

Records are grouped into uncompressed tar shards (WebDataset-style: <key>.jpg + <key>.npz),
which are read sequentially and fast.
"""
from __future__ import annotations

import io
import json
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import numpy as np

CACHE_VERSION = 1
RADAR_COLUMNS = ("x", "y", "z", "rcs", "vx", "vy", "age_s", "dyn_prop")
BOX_COLUMNS = ("x", "y", "z", "w", "l", "h", "yaw", "vx", "vy")


@dataclass
class CacheRecord:
    key: str
    jpeg: bytes
    arrays: Dict[str, np.ndarray]
    meta: dict

    def image(self) -> np.ndarray:
        """Decode the JPEG into an (H, W, 3) uint8 array."""
        from PIL import Image
        return np.asarray(Image.open(io.BytesIO(self.jpeg)).convert("RGB"))


def project_to_image(points_cam: np.ndarray, K: np.ndarray, width: int, height: int, min_depth: float = 1.0):
    """Project (N, 3) camera-frame points; return (uv int, depth) for points inside the image."""
    depth = points_cam[:, 2]
    front = depth > min_depth
    uv = (points_cam[front] @ K.T)[:, :2] / depth[front, None]
    u, v = np.floor(uv[:, 0]).astype(np.int64), np.floor(uv[:, 1]).astype(np.int64)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return np.stack([u[inside], v[inside]], axis=1), depth[front][inside]


def sparse_depth_nearest(uv: np.ndarray, depth: np.ndarray):
    """Keep the nearest point per pixel (lidar points can overlap after projection)."""
    if len(depth) == 0:
        return uv.astype(np.uint16), depth.astype(np.float16)
    order = np.argsort(depth)
    uv, depth = uv[order], depth[order]
    _, first = np.unique(uv[:, 0].astype(np.int64) * 65536 + uv[:, 1], return_index=True)
    return uv[first].astype(np.uint16), depth[first].astype(np.float16)


class ShardWriter:
    """Write CacheRecords into tar shards of a fixed size, plus index.json at the end."""

    def __init__(self, out_dir: Path, samples_per_shard: int = 500):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.samples_per_shard = samples_per_shard
        self.index: List[dict] = []
        self._tar: Optional[tarfile.TarFile] = None
        self._shard_id = -1
        self._in_shard = 0

    def _add(self, name: str, data: bytes) -> None:
        info = tarfile.TarInfo(name)
        info.size = len(data)
        self._tar.addfile(info, io.BytesIO(data))

    def write(self, rec: CacheRecord) -> None:
        if self._tar is None or self._in_shard >= self.samples_per_shard:
            self._next_shard()
        buf = io.BytesIO()
        np.savez_compressed(buf, meta=np.array(json.dumps(rec.meta)), **rec.arrays)
        self._add(f"{rec.key}.jpg", rec.jpeg)
        self._add(f"{rec.key}.npz", buf.getvalue())
        self.index.append({"key": rec.key, "shard": self._shard_name(), **{k: rec.meta[k] for k in ("scene", "split")}})
        self._in_shard += 1

    def _shard_name(self) -> str:
        return f"shard-{self._shard_id:06d}.tar"

    def _next_shard(self) -> None:
        if self._tar is not None:
            self._tar.close()
        self._shard_id += 1
        self._in_shard = 0
        tmp = self.out_dir / (self._shard_name() + ".part")
        self._tar = tarfile.open(tmp, "w")

    def close(self, extra_meta: Optional[dict] = None) -> None:
        if self._tar is not None:
            self._tar.close()
            for part in self.out_dir.glob("*.tar.part"):
                part.replace(part.with_suffix(""))  # finished shards get their real name
        meta = {"cache_version": CACHE_VERSION, "radar_columns": RADAR_COLUMNS, "box_columns": BOX_COLUMNS,
                "samples": len(self.index), **(extra_meta or {})}
        (self.out_dir / "index.json").write_text(json.dumps({"meta": meta, "samples": self.index}, indent=1))

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        if exc_type is None:
            self.close()
        elif self._tar is not None:
            self._tar.close()


def iter_cache(cache_dir: Path, split: Optional[str] = None) -> Iterator[CacheRecord]:
    """Stream records from a cache in shard order (optionally one split only)."""
    cache_dir = Path(cache_dir)
    index = json.loads((cache_dir / "index.json").read_text())
    if index["meta"]["cache_version"] != CACHE_VERSION:
        raise RuntimeError(f"cache version {index['meta']['cache_version']} != code version {CACHE_VERSION}; rebuild")
    wanted = {s["key"] for s in index["samples"] if split is None or s["split"] == split}
    for shard in sorted({s["shard"] for s in index["samples"]}):
        yield from iter_shard(cache_dir / shard, wanted)


def list_shards(cache_dir: Path) -> List[Path]:
    """Shard files of a cache, in order (checks the cache version)."""
    cache_dir = Path(cache_dir)
    index = json.loads((cache_dir / "index.json").read_text())
    if index["meta"]["cache_version"] != CACHE_VERSION:
        raise RuntimeError(f"cache version {index['meta']['cache_version']} != code version {CACHE_VERSION}; rebuild")
    return [cache_dir / s for s in sorted({s["shard"] for s in index["samples"]})]


def iter_shard(shard_path: Path, wanted: Optional[set] = None, split: Optional[str] = None) -> Iterator[CacheRecord]:
    """Stream the records of one shard; filter by key set and/or split."""
    pending: Dict[str, bytes] = {}
    with tarfile.open(shard_path, "r|") as tar:
        for member in tar:
            key, ext = member.name.rsplit(".", 1)
            pending[ext] = tar.extractfile(member).read()
            if "jpg" in pending and "npz" in pending:
                if wanted is None or key in wanted:
                    with np.load(io.BytesIO(pending["npz"])) as z:
                        meta = json.loads(str(z["meta"]))
                        if split is None or meta.get("split") == split:
                            arrays = {k: z[k] for k in z.files if k != "meta"}
                            yield CacheRecord(key, pending["jpg"], arrays, meta)
                pending = {}


def iter_caches(cache_dirs, split: Optional[str] = None) -> Iterator[CacheRecord]:
    """Stream records from several cache folders in turn (e.g. one per downloaded dataset part)."""
    for d in cache_dirs:
        yield from iter_cache(Path(d), split)
