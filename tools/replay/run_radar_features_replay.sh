#!/usr/bin/env bash
# Replay a recording into ego_motion_node + radar_preproc_node (reference = camera) and check the model's
# radar input /radar/front/features (run inside the dev container):
#   bash tools/replay/run_radar_features_replay.sh [bag] [rate]
set -eo pipefail
BAG=${1:-outputs/mcap/scene-0061}
RATE=${2:-1.0}
export ROS_LOCALHOST_ONLY=1                 # isolate this run (see run_ego_motion_replay.sh)
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-42}
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash

ros2_ws/install/rcf_ego_motion/lib/rcf_ego_motion/ego_motion_node &
EGO=$!
ros2_ws/install/rcf_radar_preproc/lib/rcf_radar_preproc/radar_preproc_node --ros-args -p reference:=camera &
RADAR=$!
python tools/replay/check_radar_features.py --bag "$BAG" &
CHECK=$!
sleep 2
python tools/replay/replay_mcap.py --bag "$BAG" --rate "$RATE" \
  --topics /vehicle/wheel_speeds /vehicle/imu /vehicle/steering /radar/front/points /camera/front/camera_info /tf
wait $CHECK
for P in $RADAR $EGO; do kill -TERM $P 2>/dev/null || true; done
for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 $RADAR 2>/dev/null || kill -0 $EGO 2>/dev/null || break; sleep 0.3; done
kill -9 $RADAR $EGO 2>/dev/null || true
echo "replay finished"
