#!/usr/bin/env bash
# Start CARLA (native ROS 2) and run the simulation driver in the dev container; spot-check its topics.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=outputs/carla
mkdir -p "$OUT"; rm -f "$OUT/sim_driver.log"
docker rm -f carla >/dev/null 2>&1 || true
docker run -d --rm --name carla --gpus all --net=host --ipc=host \
  -e NVIDIA_DRIVER_CAPABILITIES=all carlasim/carla:0.9.16 \
  bash CarlaUE4.sh -RenderOffScreen -nosound -quality-level=Low --ros2 >/dev/null
trap 'docker logs carla > "$OUT/carla_server.log" 2>&1 || true; docker stop carla >/dev/null 2>&1 || true' EXIT

docker run --rm --net=host --ipc=host --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD":/workspace -w /workspace -e DUR="${DUR:-60}" rcf-front-dev:latest bash -c '
  source /opt/ros/humble/setup.bash
  python tools/carla/sim_driver.py --duration "$DUR" > outputs/carla/sim_driver.log 2>&1 &
  D=$!
  until grep -q DRIVING outputs/carla/sim_driver.log || ! kill -0 $D 2>/dev/null; do sleep 1; done
  echo "== one wheel-speed message"
  timeout 15 ros2 topic echo --once /vehicle/wheel_speeds | grep -A5 "^velocity" || true
  echo "== one steering message"
  timeout 15 ros2 topic echo --once /vehicle/steering | grep -A1 "^position" || true
  wait $D || true
  echo "== driver report"
  grep -v heartbeat outputs/carla/sim_driver.log | tail -45' 2>&1 \
  | grep -v -E "^(==========|== CUDA ==)$|NVIDIA|CUDA Version|license|License|container image|conv$|enience|docs.nvidia|Use the|^$"
