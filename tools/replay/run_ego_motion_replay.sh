#!/usr/bin/env bash
# Replay a recording into the C++ ego_motion node and check its output (run inside the dev container).
#   bash tools/replay/run_ego_motion_replay.sh [bag] [rate]
set -eo pipefail
BAG=${1:-outputs/mcap/scene-0061}
RATE=${2:-1.0}
# isolate this run: only nodes inside this container can talk to each other (another container or an
# earlier run left running on the same machine would otherwise join the same topics)
export ROS_LOCALHOST_ONLY=1
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-42}
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash

# start the binary directly (not via "ros2 run") so that the stop signal reaches the node itself
ros2_ws/install/rcf_ego_motion/lib/rcf_ego_motion/ego_motion_node &
NODE=$!
python tools/replay/check_ego_motion.py --bag "$BAG" &
CHECK=$!
sleep 2
python tools/replay/replay_mcap.py --bag "$BAG" --rate "$RATE" \
  --topics /vehicle/wheel_speeds /vehicle/imu /vehicle/steering
wait $CHECK
kill -TERM $NODE 2>/dev/null || true   # background jobs ignore SIGINT in scripts; TERM stops rclcpp cleanly
for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 $NODE 2>/dev/null || break; sleep 0.3; done
kill -9 $NODE 2>/dev/null || true   # last resort, never leave the node running
echo "replay finished"
