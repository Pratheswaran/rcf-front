"""Tests for stream-and-prune extraction using a small synthetic nuScenes-like archive."""
import io
import tarfile

import pytest

from rcf.data.stream_extract import (
    NUSCENES_FRONT_PREFIXES, DiskGuardError, normalize_member_name, stream_extract,
)

FILES = {
    "samples/CAM_FRONT/a.jpg": b"front image",
    "samples/CAM_BACK/b.jpg": b"back image, not needed",
    "samples/RADAR_FRONT/c.pcd": b"radar keyframe",
    "sweeps/RADAR_FRONT/d.pcd": b"radar sweep",
    "sweeps/RADAR_BACK_LEFT/e.pcd": b"other radar",
    "samples/LIDAR_TOP/f.pcd.bin": b"lidar" * 100,
    "./sweeps/CAM_FRONT/g.jpg": b"camera sweep",
}


def _archive(files, extra=None) -> io.BytesIO:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in {**files, **(extra or {})}.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    buf.seek(0)
    return buf


def _files(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


def test_keeps_only_front_sensor_files(tmp_path):
    stats = stream_extract(_archive(FILES), tmp_path, NUSCENES_FRONT_PREFIXES, min_free_gb=0)
    assert _files(tmp_path) == ["samples/CAM_FRONT/a.jpg", "samples/RADAR_FRONT/c.pcd", "sweeps/RADAR_FRONT/d.pcd"]
    assert (tmp_path / "samples/CAM_FRONT/a.jpg").read_bytes() == b"front image"
    assert stats.kept_files == 3 and stats.skipped_files == 4


def test_leading_dot_slash_is_normalized(tmp_path):
    stream_extract(_archive(FILES), tmp_path, ["sweeps/CAM_FRONT/"], min_free_gb=0)
    assert _files(tmp_path) == ["sweeps/CAM_FRONT/g.jpg"]


def test_unsafe_paths_are_rejected(tmp_path):
    out = tmp_path / "out"
    stats = stream_extract(_archive({}, {"samples/CAM_FRONT/../../evil.jpg": b"x", "/etc/evil": b"x"}),
                           out, ["samples/", "etc/"], min_free_gb=0)
    assert stats.kept_files == 0 and len(stats.rejected) == 2
    assert not (tmp_path / "evil.jpg").exists()
    assert normalize_member_name("./samples/x") == "samples/x"


def test_resume_skips_complete_files(tmp_path):
    stream_extract(_archive(FILES), tmp_path, NUSCENES_FRONT_PREFIXES, min_free_gb=0)
    stats = stream_extract(_archive(FILES), tmp_path, NUSCENES_FRONT_PREFIXES, min_free_gb=0)
    assert stats.resumed_files == 3 and stats.kept_files == 0


def test_dry_run_writes_nothing(tmp_path):
    stats = stream_extract(_archive(FILES), tmp_path, NUSCENES_FRONT_PREFIXES, min_free_gb=0, dry_run=True)
    assert stats.kept_files == 3 and _files(tmp_path) == []


def test_disk_guard_stops_cleanly(tmp_path):
    with pytest.raises(DiskGuardError):
        stream_extract(_archive(FILES), tmp_path, NUSCENES_FRONT_PREFIXES, min_free_gb=15,
                       free_bytes=lambda p: int(10e9))  # pretend only 10 GB are free
    assert not list(tmp_path.rglob("*.part"))
