#!/usr/bin/env bash
# Replay a recording through ego_motion_node -> radar_preproc_node (reference = camera) -> safety_monitor_node and
# check every frame against the Python monitor (no GPU needed):
#   bash tools/replay/run_monitor_replay.sh [bag] [rate]
# Extra node parameters via MONITOR_ARGS, e.g. MONITOR_ARGS="-p camera_timeout_s:=0.75" for 2 Hz keyframe bags.
# Fault-injection recordings: FAULT=<bag>.fault.json adds the detection latency / recovery measurement.
set -eo pipefail
BAG=${1:-outputs/mcap/scene-0061}
RATE=${2:-1.0}
OUT=${OUT:-outputs/replay/monitor_check.json}
export ROS_LOCALHOST_ONLY=1
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-42}
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash

# EGO_FAKE=overspeed|loss: a scripted /ego/twist instead of ego_motion_node (REQ_SYS_016 checks, fake_twist.py)
if [ -n "${EGO_FAKE:-}" ]; then
  FAULT=${FAULT:-outputs/replay/ego_${EGO_FAKE}.fault.json}
  python tools/replay/fake_twist.py --bag "$BAG" --profile "$EGO_FAKE" --fault-out "$FAULT" --write-only
  python tools/replay/fake_twist.py --bag "$BAG" --profile "$EGO_FAKE" &
else
  ros2_ws/install/rcf_ego_motion/lib/rcf_ego_motion/ego_motion_node &
fi
EGO=$!
ros2_ws/install/rcf_radar_preproc/lib/rcf_radar_preproc/radar_preproc_node --ros-args -p reference:=camera &
RADAR=$!
# radar health (v1.1, REQ_SYS_008): CAN vs radar ego speed -> /ego/radar_health -> monitor reason ego_inconsistent
SIGN=$(python3 -c "import json; print(json.load(open('outputs/ego/radar_ego_v1.0-mini.json'))['doppler_sign'])" 2>/dev/null || echo 1.0)
ros2_ws/install/rcf_ego_motion/lib/rcf_ego_motion/radar_health_node --ros-args -p doppler_sign:="$SIGN" &
RH=$!
# shellcheck disable=SC2086
ros2_ws/install/rcf_safety_monitor/lib/rcf_safety_monitor/safety_monitor_node --ros-args \
  --params-file ros2_ws/src/rcf_safety_monitor/config/thresholds.yaml ${MONITOR_ARGS} &
MON=$!
set +e
python tools/replay/check_monitor.py --bag "$BAG" --out "$OUT" ${FAULT:+--fault "$FAULT"} &
CHECK=$!
sleep 2
python tools/replay/replay_mcap.py --bag "$BAG" --rate "$RATE" \
  --topics /vehicle/wheel_speeds /vehicle/imu /vehicle/steering /radar/front/points \
           /camera/front/camera_info /camera/front/image/compressed /tf
wait $CHECK
STATUS=$?
for P in $MON $RH $RADAR $EGO; do kill -TERM $P 2>/dev/null || true; done
for _ in 1 2 3 4 5 6 7 8 9 10; do
  kill -0 $MON 2>/dev/null || kill -0 $RADAR 2>/dev/null || kill -0 $EGO 2>/dev/null || break
  sleep 0.3
done
kill -9 $MON $RH $RADAR $EGO 2>/dev/null || true
echo "replay finished"
exit $STATUS
