#!/usr/bin/env bash
# Record a short CARLA native ROS 2 drive (all topics) to a rosbag2 for offline adapter development.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=outputs/carla
DUR=${DUR:-30}
BAG=$OUT/sim_bag_${DUR}s
mkdir -p "$OUT"; rm -rf "$BAG"; rm -f "$OUT/record_client.log"
docker rm -f carla >/dev/null 2>&1 || true
docker run -d --rm --name carla --gpus all --net=host --ipc=host \
  -e NVIDIA_DRIVER_CAPABILITIES=all carlasim/carla:0.9.16 \
  bash CarlaUE4.sh -RenderOffScreen -nosound -quality-level=Low --ros2 >/dev/null
trap 'docker logs carla > "$OUT/carla_server.log" 2>&1 || true; docker stop carla >/dev/null 2>&1 || true' EXIT

python3 tools/carla/ros2_smoke.py --duration "$DUR" --out "$OUT/record_client.json" \
  > "$OUT/record_client.log" 2>&1 &
CLIENT=$!
echo "waiting for CARLA and the sensors ..."
for _ in $(seq 120); do
  grep -q "SENSORS UP" "$OUT/record_client.log" && break
  kill -0 "$CLIENT" 2>/dev/null || { cat "$OUT/record_client.log"; exit 1; }
  sleep 2
done

docker run --rm --net=host --ipc=host --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$PWD":/workspace -w /workspace -e BAG="$BAG" rcf-front-dev:latest bash -c '
  source /opt/ros/humble/setup.bash
  ros2 bag record -a -o "$BAG" > /tmp/rec.log 2>&1 &
  REC=$!
  until grep -q "\"ticks\"" outputs/carla/record_client.log; do sleep 1; done
  kill -INT $REC; wait $REC || true
  ros2 bag info "$BAG"' 2>&1 | grep -v -E "^(==|$)|NVIDIA|CUDA|license|License|container|Container|conv|enience|docs.nvidia|Use the"

wait "$CLIENT" || true
echo "recording in $BAG"
