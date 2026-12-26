"""Tests for the cache format: shard round trip, split filtering, projection and sparse depth."""
import io
import json

import numpy as np
import pytest
from PIL import Image

from rcf.data import sample_cache as sc


def _jpeg(w=16, h=8) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (10, 120, 200)).save(buf, format="JPEG")
    return buf.getvalue()


def _record(i: int, split: str) -> sc.CacheRecord:
    arrays = {"radar": np.full((3, 8), i, np.float32), "labels": np.array([i % 4], np.int8),
              "depth_uv": np.array([[1, 2]], np.uint16), "depth_m": np.array([5.5], np.float16)}
    return sc.CacheRecord(f"tok{i:03d}", _jpeg(), arrays, {"scene": f"scene-{i // 2}", "split": split, "token": i})


def test_roundtrip_across_shards(tmp_path):
    with sc.ShardWriter(tmp_path, samples_per_shard=2) as w:
        for i in range(5):
            w.write(_record(i, "train" if i < 4 else "val"))
    assert sorted(p.name for p in tmp_path.glob("*.tar")) == [f"shard-00000{k}.tar" for k in range(3)]
    assert not list(tmp_path.glob("*.part"))
    recs = list(sc.iter_cache(tmp_path))
    assert [r.key for r in recs] == [f"tok{i:03d}" for i in range(5)]
    np.testing.assert_array_equal(recs[3].arrays["radar"], np.full((3, 8), 3, np.float32))
    assert recs[0].meta["scene"] == "scene-0" and recs[0].image().shape == (8, 16, 3)
    assert json.loads((tmp_path / "index.json").read_text())["meta"]["samples"] == 5


def test_split_filter(tmp_path):
    with sc.ShardWriter(tmp_path, samples_per_shard=10) as w:
        for i in range(5):
            w.write(_record(i, "train" if i < 4 else "val"))
    assert [r.key for r in sc.iter_cache(tmp_path, split="val")] == ["tok004"]


def test_version_mismatch_is_refused(tmp_path):
    with sc.ShardWriter(tmp_path) as w:
        w.write(_record(0, "train"))
    idx = json.loads((tmp_path / "index.json").read_text())
    idx["meta"]["cache_version"] = 999
    (tmp_path / "index.json").write_text(json.dumps(idx))
    with pytest.raises(RuntimeError):
        next(sc.iter_cache(tmp_path))


def test_projection_and_nearest_depth():
    K = np.array([[100.0, 0, 50], [0, 100.0, 25], [0, 0, 1]])
    pts = np.array([[0, 0, 10.0], [0, 0, 5.0], [0, 0, -3.0], [100, 0, 10.0]])  # same pixel twice, behind, outside
    uv, d = sc.project_to_image(pts, K, width=100, height=50)
    assert uv.tolist() == [[50, 25], [50, 25]] and d.tolist() == [10.0, 5.0]
    uv1, d1 = sc.sparse_depth_nearest(uv, d)
    assert uv1.tolist() == [[50, 25]] and float(d1[0]) == 5.0 and uv1.dtype == np.uint16


def test_iter_caches_chains_parts(tmp_path):
    for part, rng in (("part01", range(0, 3)), ("part02", range(3, 5))):
        with sc.ShardWriter(tmp_path / part) as w:
            for i in rng:
                w.write(_record(i, "train"))
    keys = [r.key for r in sc.iter_caches([tmp_path / "part01", tmp_path / "part02"])]
    assert keys == [f"tok{i:03d}" for i in range(5)]
