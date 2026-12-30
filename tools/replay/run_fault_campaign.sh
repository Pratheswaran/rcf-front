#!/usr/bin/env bash
# Fault-injection campaign for the safety monitor (inside the dev container, no GPU needed):
# for every fault case, write a copy of the drive with the fault on from 8 s to 11 s (inject_faults.py), replay
# it through ego_motion -> radar_preproc -> safety_monitor, check C++ = Python and measure detection latency
# (REQ_SYS_002, 300 ms) and recovery; then summarise all cases in one table and figure.
#   bash tools/replay/run_fault_campaign.sh [bag]
set -o pipefail
BAG=${1:-outputs/mcap/scene-0061}
NAME=$(basename "$BAG")
CASES=${CASES:-"cam_black cam_blockage cam_blur cam_glare cam_dropout cam_frozen radar_loss"}
OUTDIR=${OUTDIR:-outputs/replay/faults}
mkdir -p "$OUTDIR"
for F in $CASES; do
  FB=outputs/mcap_faults/${NAME}_${F}
  [ -f "$FB.fault.json" ] || python tools/replay/inject_faults.py --bag "$BAG" --fault "$F" --out "$FB" || exit 1
  echo "=== $F"
  FAULT="$FB.fault.json" OUT="$OUTDIR/${NAME}_${F}.json" bash tools/replay/run_monitor_replay.sh "$FB" 2>&1 \
    | grep -E "^(recorded|camera metrics|per-frame|active mode|false alarms|FAULT|  active modes|PASS|FAIL)" 
done
python tools/replay/fault_campaign_summary.py --dir "$OUTDIR" --name "$NAME"
