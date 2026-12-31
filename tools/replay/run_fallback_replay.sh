#!/usr/bin/env bash
# Fallback paths end to end (Step 76, ADR-0025): replay a recording through ego_motion_node -> radar_preproc_node
# (reference = camera) -> safety_monitor_node + fusion_trt_node with the fusion, radar-only and camera-only engines,
# and check every frame against the Python runtime with the engine the node says it used (run inside the dev
# container with --gpus all):   bash tools/replay/run_fallback_replay.sh [bag]
set -eo pipefail
BAG=${1:-outputs/mcap/scene-0061}
ENGINE=${ENGINE:-checkpoints/engines/rcf_fusion_v0.2_fp16conv.plan}
RADAR_ENGINE=${RADAR_ENGINE:-checkpoints/engines/rcf_radar_baseline_fp32.plan}
CAMERA_ENGINE=${CAMERA_ENGINE:-checkpoints/engines/rcf_camera_baseline_fp32.plan}
OUT=${OUT:-outputs/replay/fallback}
NAME=$(basename "$BAG")
mkdir -p "$OUT"
export ROS_LOCALHOST_ONLY=1
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-42}
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash

ros2_ws/install/rcf_ego_motion/lib/rcf_ego_motion/ego_motion_node &
EGO=$!
ros2_ws/install/rcf_radar_preproc/lib/rcf_radar_preproc/radar_preproc_node --ros-args -p reference:=camera &
RADAR=$!
ros2_ws/install/rcf_safety_monitor/lib/rcf_safety_monitor/safety_monitor_node --ros-args \
  --params-file ros2_ws/src/rcf_safety_monitor/config/thresholds.yaml > "$OUT/$NAME.monitor.log" 2>&1 &
MON=$!
ros2_ws/install/rcf_fusion_trt/lib/rcf_fusion_trt/fusion_trt_node --ros-args -p engine:="$ENGINE" \
  -p radar_engine:="$RADAR_ENGINE" -p camera_engine:="$CAMERA_ENGINE" \
  --params-file ros2_ws/src/rcf_fusion_trt/config/uncertainty.yaml > "$OUT/$NAME.fusion.log" 2>&1 &
FUSION=$!
set +e
python tools/replay/check_fusion_trt.py --bag "$BAG" --engine "$ENGINE" --radar-engine "$RADAR_ENGINE" \
  --camera-engine "$CAMERA_ENGINE" --out "$OUT" &
CHECK=$!
sleep 6                                      # three engines to deserialize
python tools/replay/replay_mcap.py --bag "$BAG" \
  --topics /vehicle/wheel_speeds /vehicle/imu /vehicle/steering /radar/front/points \
           /camera/front/camera_info /camera/front/image/compressed /tf
wait $CHECK
STATUS=$?
for P in $FUSION $MON $RADAR $EGO; do kill -TERM $P 2>/dev/null || true; done
for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 $FUSION 2>/dev/null || kill -0 $MON 2>/dev/null || kill -0 $RADAR 2>/dev/null || kill -0 $EGO 2>/dev/null || break; sleep 0.3; done
kill -9 $FUSION $MON $RADAR $EGO 2>/dev/null || true
grep -h -E "frames [0-9]+ \(" "$OUT/$NAME.fusion.log" | tail -1
exit $STATUS
