#!/usr/bin/env bash
# Ingest one nuScenes trainval part that was downloaded with the browser:
# keyframe blob + radar blob -> keep front camera, front radar (all scans) and lidar keyframes -> delete archives.
# Usage (from the repo root):  bash tools/data/ingest_part.sh 2      (for part 2)
set -euo pipefail
N=$(printf "%02d" "$1")
DL="${DL:-$HOME/Downloads}"
KF="v1.0-trainval${N}_keyframes.tgz"
RD="v1.0-trainval${N}_blobs_radar.tgz"
for f in "$KF" "$RD"; do
  if [ ! -f "$DL/$f" ]; then
    echo "Missing $DL/$f (still downloading? Chrome shows .crdownload while busy)"; exit 1
  fi
done
mv "$DL/$KF" "$DL/$RD" "$HOME/datasets/"
make docker-run-rw CMD="python tools/data/stream_extract_nuscenes.py --input /datasets_rw/$KF --label trainval${N}_keyframes --lidar-keyframes --out /datasets_rw/nuscenes"
make docker-run-rw CMD="python tools/data/stream_extract_nuscenes.py --input /datasets_rw/$RD --label trainval${N}_radar --out /datasets_rw/nuscenes"
rm "$HOME/datasets/$KF" "$HOME/datasets/$RD"   # only reached if both extractions succeeded (set -e)
echo "Part $N ingested and archives deleted."
