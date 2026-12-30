#!/usr/bin/env bash
# Measure CARLA's brake map: cruise at 50 km/h, brake to a stop with fixed pedal 0.2 ... 1.0.
set -euo pipefail
cd "$(dirname "$0")/../.."
docker rm -f carla >/dev/null 2>&1 || true
docker run -d --rm --name carla --gpus all --net=host --ipc=host \
  -e NVIDIA_DRIVER_CAPABILITIES=all carlasim/carla:0.9.16 \
  bash CarlaUE4.sh -RenderOffScreen -nosound -quality-level=Low >/dev/null
trap 'docker stop carla >/dev/null 2>&1 || true' EXIT
docker run --rm --net=host --ipc=host --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -e PYTHONPATH=/workspace/perception -v "$PWD":/workspace -w /workspace rcf-front-dev:latest bash -c '
  source /opt/ros/humble/setup.bash; source ros2_ws/install/setup.bash
  python tools/carla/sim_driver.py --scenario brake_map --no-sensors --speed 13.89 --duration 300 \
    --out outputs/carla/brake_map.json --params-out outputs/carla/ego_motion_carla_check.yaml \
    > outputs/carla/brake_map_driver.log 2>&1 || { echo "DRIVER FAILED"; tail -20 outputs/carla/brake_map_driver.log; }
  python tools/carla/plot_brake_map.py' 2>&1 \
  | grep -v -E "^(==========|== CUDA ==)$|NVIDIA|CUDA Version|license|License|container image|conv$|enience|docs.nvidia|Use the|^$"
