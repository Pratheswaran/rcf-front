#!/usr/bin/env bash
# Closed loop, first slice: CARLA + sim driver + the production C++ ego_motion node; record and analyse.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=outputs/carla
BAG=$OUT/ego_check_bag
mkdir -p "$OUT"; rm -rf "$BAG"
[ -f "$OUT/ego_motion_carla.yaml" ] || { echo "run tools/carla/run_sim_driver.sh first (writes the calibration)"; exit 1; }
docker rm -f carla >/dev/null 2>&1 || true
docker run -d --rm --name carla --gpus all --net=host --ipc=host \
  -e NVIDIA_DRIVER_CAPABILITIES=all carlasim/carla:0.9.16 \
  bash CarlaUE4.sh -RenderOffScreen -nosound -quality-level=Low --ros2 >/dev/null
trap 'docker logs carla > "$OUT/carla_server.log" 2>&1 || true; docker stop carla >/dev/null 2>&1 || true' EXIT

docker run --rm --net=host --ipc=host --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD":/workspace -w /workspace -e DUR="${DUR:-90}" -e BAG="$BAG" rcf-front-dev:latest bash -c '
  source /opt/ros/humble/setup.bash
  source ros2_ws/install/setup.bash
  ros2_ws/install/rcf_ego_motion/lib/rcf_ego_motion/ego_motion_node --ros-args \
    --params-file outputs/carla/ego_motion_carla.yaml -p use_sim_time:=true > outputs/carla/ego_node.log 2>&1 &
  N=$!
  ros2 bag record -o "$BAG" /vehicle/wheel_speeds /vehicle/steering /vehicle/imu /vehicle/twist /ego/twist \
    /carla/ego/front_radar/point_cloud /tf_static /clock > /tmp/rec.log 2>&1 &
  R=$!
  sleep 3
  python tools/carla/sim_driver.py --duration "$DUR" --params-out outputs/carla/ego_motion_carla_check.yaml \
    > outputs/carla/sim_driver.log 2>&1 || true
  sleep 2
  kill -INT $R; wait $R || true
  kill -TERM $N; wait $N || true
  echo "== driver geometry"
  python -c "import json; print(json.dumps(json.load(open(\"outputs/carla/sim_driver.json\"))[\"geometry\"], indent=1))"
  echo "== analysis"
  python tools/carla/sim_ego_check.py --bag "$BAG"' 2>&1 \
  | grep -v -E "^(==========|== CUDA ==)$|NVIDIA|CUDA Version|license|License|container image|conv$|enience|docs.nvidia|Use the|^$"
