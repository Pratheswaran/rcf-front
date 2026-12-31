#!/usr/bin/env bash
# Replay a recording through radar_health_node and check it against the Python reference (v1.1, REQ_SYS_007/008;
# no GPU needed):   bash tools/replay/run_radar_health_replay.sh [bag]
# FAULT=<bag>.fault.json (wheel faults from inject_faults.py) adds the time to the first INCONSISTENT.
# The Doppler sign comes from the Week 3 study (outputs/ego/radar_ego_v1.0-mini.json), +1 if that file is missing.
set -eo pipefail
BAG=${1:-outputs/mcap/scene-0061}
OUT=${OUT:-outputs/replay/radar_health_check.json}
export ROS_LOCALHOST_ONLY=1
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-42}
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
SIGN=$(python3 -c "import json; print(json.load(open('outputs/ego/radar_ego_v1.0-mini.json'))['doppler_sign'])" 2>/dev/null || echo 1.0)
echo "Doppler sign: $SIGN"
ros2_ws/install/rcf_ego_motion/lib/rcf_ego_motion/radar_health_node --ros-args -p doppler_sign:="$SIGN" &
NODE=$!
set +e
python tools/replay/check_radar_health.py --bag "$BAG" --out "$OUT" --doppler-sign "$SIGN" ${FAULT:+--fault "$FAULT"} &
CHECK=$!
sleep 2
python tools/replay/replay_mcap.py --bag "$BAG" --topics /vehicle/wheel_speeds /vehicle/imu /radar/front/points /tf
wait $CHECK
STATUS=$?
kill -TERM $NODE 2>/dev/null || true
for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 $NODE 2>/dev/null || break; sleep 0.3; done
kill -9 $NODE 2>/dev/null || true
exit $STATUS
