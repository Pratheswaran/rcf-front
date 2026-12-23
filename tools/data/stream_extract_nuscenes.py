"""Stream a nuScenes archive and keep only the front-sensor files (stream-and-prune, ADR-0006).

The archive is never saved. Either give a local file, or pipe a download straight in with "-":

    # local archive
    python tools/data/stream_extract_nuscenes.py --input /path/v1.0-trainval01_blobs.tgz
    # straight from a download link (the link comes from the nuScenes download page)
    curl -L "<link>" | python tools/data/stream_extract_nuscenes.py --input - --label trainval01

Default keeps: samples/CAM_FRONT, samples/RADAR_FRONT, sweeps/RADAR_FRONT.
Optional: --camera-sweeps (all ~12 Hz front images, ~5x more camera data),
          --lidar-keyframes (large; only for building depth targets, then delete).
"""
import argparse
import json
import sys
import time
from pathlib import Path

from rcf.data.stream_extract import (
    CAMERA_SWEEP_PREFIX, LIDAR_KEYFRAME_PREFIX, NUSCENES_FRONT_PREFIXES, DiskGuardError, stream_extract,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", required=True, help='archive path, or "-" to read from a pipe')
    ap.add_argument("--out", default="/datasets_rw/nuscenes_front", help="output root")
    ap.add_argument("--label", default=None, help="name recorded in the manifest (default: file name)")
    ap.add_argument("--camera-sweeps", action="store_true")
    ap.add_argument("--lidar-keyframes", action="store_true")
    ap.add_argument("--min-free-gb", type=float, default=15.0)
    ap.add_argument("--dry-run", action="store_true", help="count what would be kept, write nothing")
    args = ap.parse_args()

    prefixes = list(NUSCENES_FRONT_PREFIXES)
    if args.camera_sweeps:
        prefixes.append(CAMERA_SWEEP_PREFIX)
    if args.lidar_keyframes:
        prefixes.append(LIDAR_KEYFRAME_PREFIX)
    label = args.label or (Path(args.input).name if args.input != "-" else "stdin")
    out = Path(args.out)

    def progress(s):
        print(f"  kept {s.kept_files} files ({s.kept_bytes / 1e9:.2f} GB), "
              f"skipped {s.skipped_bytes / 1e9:.2f} GB, {s.seconds:.0f} s", flush=True)

    print(f"Keeping: {', '.join(prefixes)}\nOutput:  {out}{'  (DRY RUN)' if args.dry_run else ''}")
    stream = sys.stdin.buffer if args.input == "-" else open(args.input, "rb")
    status = "ok"
    try:
        stats = stream_extract(stream, out, prefixes, args.min_free_gb, args.dry_run, progress)
    except DiskGuardError as exc:
        print(f"STOPPED: {exc}")
        return 2
    finally:
        if stream is not sys.stdin.buffer:
            stream.close()

    total = stats.kept_bytes + stats.skipped_bytes
    print(f"\nDone in {stats.seconds:.0f} s: kept {stats.kept_files} files ({stats.kept_bytes / 1e9:.2f} GB), "
          f"resumed {stats.resumed_files}, discarded {stats.skipped_bytes / 1e9:.2f} GB "
          f"({stats.skipped_bytes / total:.0%} of the files not already on disk)" if total else
          f"\nNothing new to keep (resumed {stats.resumed_files} files already on disk).")
    if stats.rejected:
        print(f"Rejected {len(stats.rejected)} unsafe paths, e.g. {stats.rejected[:3]}")
        status = "rejected_paths"
    if not args.dry_run:
        with open(out / "_extract_manifest.jsonl", "a") as f:
            f.write(json.dumps({"label": label, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "status": status,
                                "prefixes": prefixes, "kept_files": stats.kept_files,
                                "kept_bytes": stats.kept_bytes, "resumed_files": stats.resumed_files,
                                "skipped_bytes": stats.skipped_bytes, "seconds": round(stats.seconds, 1)}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
