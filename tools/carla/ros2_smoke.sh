#!/usr/bin/env bash
# Closed-loop smoke test: CARLA 0.9.16 native ROS 2 -> ROS 2 Humble dev container.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=outputs/carla
mkdir -p "$OUT"
docker rm -f carla >/dev/null 2>&1 || true
docker run -d --rm --name carla --gpus all --net=host --ipc=host \
  -e NVIDIA_DRIVER_CAPABILITIES=all carlasim/carla:0.9.16 \
  bash CarlaUE4.sh -RenderOffScreen -nosound -quality-level=Low --ros2 >/dev/null
trap 'docker logs carla > "$OUT/carla_server.log" 2>&1 || true; docker stop carla >/dev/null 2>&1 || true' EXIT

python3 tools/carla/ros2_smoke.py --duration "${DUR:-90}" --cam-width "${CAM_W:-1600}" --cam-height "${CAM_H:-900}" > "$OUT/ros2_smoke_client.log" 2>&1 &
CLIENT=$!
echo "waiting for CARLA and the sensors ..."
for _ in $(seq 120); do
  grep -q "SENSORS UP" "$OUT/ros2_smoke_client.log" && break
  kill -0 "$CLIENT" 2>/dev/null || { cat "$OUT/ros2_smoke_client.log"; exit 1; }
  sleep 2
done

docker run --rm --net=host --ipc=host --user "$(id -u):$(id -g)" -e HOME=/tmp -e SIG="${SIG:-INT}" \
  rcf-front-dev:latest bash -c '
  source /opt/ros/humble/setup.bash
  echo "== topics seen from the dev container"
  ros2 topic list --no-daemon --spin-time 3 | tee /tmp/t.txt
  for t in $(grep -E "^/carla/.*(point_cloud|image)$" /tmp/t.txt | sort -r); do
    echo "   start $(date +%H:%M:%S)"
    echo "== messages arriving on $t"
    timeout -s "$SIG" 10 ros2 topic hz --window 50 "$t" 2>&1 | tail -2 || true
  done' | tee "$OUT/ros2_smoke_topics.log"

wait "$CLIENT" || true
echo "== simulator side"
grep -v heartbeat "$OUT/ros2_smoke_client.log" | tail -14
echo "last heartbeat: $(grep heartbeat "$OUT/ros2_smoke_client.log" | tail -1)"
