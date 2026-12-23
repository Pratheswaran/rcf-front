"""Stream-and-prune extraction for large dataset archives (ADR-0006).

Reads a (possibly gzip-compressed) tar archive as a stream, so the archive itself is never stored:
the data can be piped straight from a download. Only members whose path starts with one of the
`keep_prefixes` are written to disk; everything else is read and discarded.

Safety features:
- refuses paths that would escape the output folder ("../", absolute paths, links)
- resume: files that already exist with the right size are skipped
- disk guard: stops cleanly if free space falls below a threshold
- writes each file to a temporary name first, so an interrupted run never leaves half-written files
"""
from __future__ import annotations

import shutil
import tarfile
import time
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Callable, Iterable, Optional

# Keyframe camera images + all radar scans (keyframes and sweeps): what the fusion model needs.
NUSCENES_FRONT_PREFIXES = (
    "samples/CAM_FRONT/",
    "samples/RADAR_FRONT/",
    "sweeps/RADAR_FRONT/",
)
CAMERA_SWEEP_PREFIX = "sweeps/CAM_FRONT/"
LIDAR_KEYFRAME_PREFIX = "samples/LIDAR_TOP/"


class DiskGuardError(RuntimeError):
    """Raised when free disk space drops below the configured minimum."""


@dataclass
class ExtractStats:
    kept_files: int = 0
    kept_bytes: int = 0
    resumed_files: int = 0
    skipped_files: int = 0
    skipped_bytes: int = 0
    rejected: list = field(default_factory=list)
    seconds: float = 0.0


def normalize_member_name(name: str) -> Optional[str]:
    """Return a safe relative POSIX path, or None if the path could escape the output folder."""
    path = PurePosixPath(name)
    if path.is_absolute():
        return None
    parts = [p for p in path.parts if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        return None
    return "/".join(parts)


def stream_extract(
    fileobj: BinaryIO,
    out_root: Path,
    keep_prefixes: Iterable[str],
    min_free_gb: float = 15.0,
    dry_run: bool = False,
    progress: Optional[Callable[[ExtractStats], None]] = None,
    progress_every: int = 2000,
    free_bytes: Callable[[Path], int] = lambda p: shutil.disk_usage(p).free,
) -> ExtractStats:
    """Extract only the wanted members of a tar stream into out_root."""
    prefixes = tuple(keep_prefixes)
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    min_free = int(min_free_gb * 1e9)
    stats = ExtractStats()
    start = time.monotonic()
    seen = 0

    with tarfile.open(fileobj=fileobj, mode="r|*") as tar:  # "r|" = streaming, no seeking
        for member in tar:
            seen += 1
            if progress and seen % progress_every == 0:
                stats.seconds = time.monotonic() - start
                progress(stats)
            if not member.isfile():
                continue  # directories are created on demand; links and devices are never extracted
            name = normalize_member_name(member.name)
            if name is None:
                stats.rejected.append(member.name)
                continue
            if not name.startswith(prefixes):
                stats.skipped_files += 1
                stats.skipped_bytes += member.size
                continue  # tarfile skips the unread data when we move to the next member

            target = out_root / name
            if target.exists() and target.stat().st_size == member.size:
                stats.resumed_files += 1
                continue
            if dry_run:
                stats.kept_files += 1
                stats.kept_bytes += member.size
                continue
            if free_bytes(out_root) - member.size < min_free:
                stats.seconds = time.monotonic() - start
                raise DiskGuardError(
                    f"free space would drop below {min_free_gb:.0f} GB; stopped after {stats.kept_files} files "
                    f"(re-run to resume once space is freed)")

            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".part")
            src = tar.extractfile(member)
            with open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1 << 20)
            tmp.replace(target)  # atomic rename: never a half-written file under the real name
            stats.kept_files += 1
            stats.kept_bytes += member.size

    stats.seconds = time.monotonic() - start
    return stats
