#!/usr/bin/env bash
# Replay campaign: every recording in a folder through the whole C++ chain (run_aeb_replay.sh), one result
# folder per scene (checks + timeline figure), then the campaign summary. Resumable: scenes that already
# have a result are skipped, so an interrupted campaign continues where it stopped.
# Run inside the dev container with --gpus all:
#     bash tools/replay/run_campaign.sh [bag_dir] [out_dir] [rate]
set -uo pipefail
BAGS=${1:-outputs/mcap_campaign}
OUT=${2:-outputs/campaign}
RATE=${3:-1.0}
mkdir -p "$OUT"
total=$(ls -d "$BAGS"/scene-* 2>/dev/null | wc -l)
[ "$total" -gt 0 ] || { echo "no recordings in $BAGS"; exit 1; }
n=0
for bag in "$BAGS"/scene-*; do
  name=$(basename "$bag")
  n=$((n + 1))
  if [ -f "$OUT/$name/aeb_check.json" ]; then
    echo "[$n/$total] $name already done"
    continue
  fi
  mkdir -p "$OUT/$name"
  start=$(date +%s)
  OUT="$OUT/$name" ROS_DOMAIN_ID=$((40 + n % 50)) bash tools/replay/run_aeb_replay.sh "$bag" "$RATE" \
    > "$OUT/$name/replay.log" 2>&1
  status=$?
  echo "[$n/$total] $name exit $status ($(( $(date +%s) - start )) s) $(grep -h 'activations:' "$OUT/$name/replay.log" | head -1)" \
    | tee -a "$OUT/campaign_log.txt"
done
python tools/replay/campaign_summary.py --dir "$OUT"
