#!/usr/bin/env bash
# Safety monitor -> AEB demo study (REQ_SYS_015), inside the dev container with --gpus all:
# the drive with the AEB event, without a fault and with glare / blur / radar stream stop switched on shortly
# before the event, each replayed through the whole chain with the monitor off and on; then table + figure.
#   bash tools/replay/run_aeb_monitor_study.sh [bag]
set -o pipefail
BAG=${1:-outputs/mcap_campaign/scene-0003}
NAME=$(basename "$BAG")
OUT=${OUT:-outputs/aeb_monitor}
MON_ARGS="-p camera_timeout_s:=0.9"          # keyframe-only recording: camera at 2 Hz
[ -d "$BAG" ] || { echo "recording $BAG not found"; exit 1; }
mkdir -p "$OUT"
run() {   # case bag off|on
  local dir="$OUT/$1_$3" status
  if [ -f "$dir/aeb_check.json" ]; then echo "$1, monitor $3: already done"; return; fi
  mkdir -p "$dir"
  if [ "$3" = on ]; then
    MONITOR=1 MONITOR_ARGS="$MON_ARGS" OUT="$dir" bash tools/replay/run_aeb_replay.sh "$2" > "$dir/replay.log" 2>&1
  else
    OUT="$dir" bash tools/replay/run_aeb_replay.sh "$2" > "$dir/replay.log" 2>&1
  fi
  status=$?
  echo "$1, monitor $3: exit $status; $(grep -h 'activations:' "$dir/replay.log" | head -1)"
}
run clean "$BAG" off
python tools/replay/aeb_monitor_study.py window --check "$OUT/clean_off/aeb_check.json" --bag "$BAG" \
  --json "$OUT/window.json" > "$OUT/window.txt" || exit 1
read -r START DUR < "$OUT/window.txt"
echo "fault window: ${START} s after the first message, ${DUR} s long (starts 2 s before the first FCW)"
run clean "$BAG" on
for F in cam_glare cam_blur radar_loss; do
  FB=outputs/mcap_faults/${NAME}_${F}_aeb
  [ -f "$FB.fault.json" ] || python tools/replay/inject_faults.py --bag "$BAG" --fault "$F" --start "$START" \
    --duration "$DUR" --out "$FB" || exit 1
  run "$F" "$FB" off
  run "$F" "$FB" on
done
python tools/replay/aeb_monitor_study.py summary --dir "$OUT" --name "$NAME"
