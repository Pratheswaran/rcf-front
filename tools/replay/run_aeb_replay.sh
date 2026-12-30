#!/usr/bin/env bash
# Replay a recording through the whole C++ chain - ego_motion -> radar_preproc (camera reference) ->
# fusion_trt -> tracker -> aeb_demo - and check the tracker and the AEB commands against the Python
# references (run inside the dev container with --gpus all):   bash tools/replay/run_aeb_replay.sh [bag] [rate]
# MONITOR=1 also runs safety_monitor_node, whose /safety/degraded the AEB node uses (REQ_SYS_015); extra
# monitor parameters via MONITOR_ARGS (e.g. "-p camera_timeout_s:=0.9" for 2 Hz keyframe recordings).
set -eo pipefail
BAG=${1:-outputs/mcap/scene-0061}
RATE=${2:-1.0}
ENGINE=${ENGINE:-checkpoints/engines/rcf_fusion_v0.2_fp16conv.plan}
OUT=${OUT:-outputs/replay}                 # result directory (one per scene in a campaign)
export ROS_LOCALHOST_ONLY=1
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-42}
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash

ros2_ws/install/rcf_ego_motion/lib/rcf_ego_motion/ego_motion_node &
EGO=$!
ros2_ws/install/rcf_radar_preproc/lib/rcf_radar_preproc/radar_preproc_node --ros-args -p reference:=camera &
RADAR=$!
ros2_ws/install/rcf_fusion_trt/lib/rcf_fusion_trt/fusion_trt_node --ros-args -p engine:="$ENGINE" \
  --params-file ros2_ws/src/rcf_fusion_trt/config/uncertainty.yaml &
FUSION=$!
ros2_ws/install/rcf_tracker/lib/rcf_tracker/tracker_node &
TRACKER=$!
ros2_ws/install/rcf_aeb_demo/lib/rcf_aeb_demo/aeb_node &
AEB=$!
MON=
if [ "${MONITOR:-0}" = 1 ]; then
  # shellcheck disable=SC2086
  ros2_ws/install/rcf_safety_monitor/lib/rcf_safety_monitor/safety_monitor_node --ros-args \
    --params-file ros2_ws/src/rcf_safety_monitor/config/thresholds.yaml ${MONITOR_ARGS:-} &
  MON=$!
fi
set +e
python tools/replay/check_tracker.py --out "$OUT/tracker_check.json" &
CHECK_T=$!
python tools/replay/check_aeb.py --out "$OUT/aeb_check.json" &
CHECK_A=$!
sleep 4                                      # engine deserialization
python tools/replay/replay_mcap.py --bag "$BAG" --rate "$RATE" \
  --topics /vehicle/wheel_speeds /vehicle/imu /vehicle/steering /radar/front/points \
           /camera/front/camera_info /camera/front/image/compressed /tf
wait $CHECK_T
ST=$?
wait $CHECK_A
SA=$?
for P in $MON $AEB $TRACKER $FUSION $RADAR $EGO; do kill -TERM $P 2>/dev/null || true; done
for _ in 1 2 3 4 5 6 7 8 9 10; do
  kill -0 $AEB 2>/dev/null || kill -0 $TRACKER 2>/dev/null || kill -0 $FUSION 2>/dev/null || \
    kill -0 $RADAR 2>/dev/null || kill -0 $EGO 2>/dev/null || break
  sleep 0.3
done
kill -9 $MON $AEB $TRACKER $FUSION $RADAR $EGO 2>/dev/null || true
echo "replay finished (tracker check $ST, aeb check $SA)"
python tools/replay/plot_replay.py --check "$OUT/aeb_check.json" --name "$(basename "$BAG")" --bag "$BAG" || true
[ $ST -eq 0 ] && [ $SA -eq 0 ]
