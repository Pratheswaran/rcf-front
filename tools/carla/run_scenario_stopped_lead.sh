#!/usr/bin/env bash
# Object-level SIL (ADR-0019): stopped lead vehicle, FMVSS 127 style. Ground truth -> tracker_node -> aeb_node
# -> brake applied in CARLA. The driver model never brakes; only the AEB can avoid the collision.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=outputs/carla
SPEED=${SPEED:-13.89}
TAG=${TAG:-stopped_lead_$(printf '%.0f' "$(echo "$SPEED*3.6" | bc)")kph}
mkdir -p "$OUT"
[ -f "$OUT/ego_motion_carla.yaml" ] || { echo "run tools/carla/run_sim_driver.sh first"; exit 1; }
FRONT=$(python3 -c "import json; print(json.load(open('$OUT/sim_driver.json'))['geometry'].get('front_bumper_from_base_m', 3.84))" 2>/dev/null || echo 3.84)
docker rm -f carla >/dev/null 2>&1 || true
docker run -d --rm --name carla --gpus all --net=host --ipc=host \
  -e NVIDIA_DRIVER_CAPABILITIES=all carlasim/carla:0.9.16 \
  bash CarlaUE4.sh -RenderOffScreen -nosound -quality-level=Low >/dev/null
trap 'docker stop carla >/dev/null 2>&1 || true' EXIT

docker run --rm --net=host --ipc=host --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -e PYTHONPATH=/workspace/perception -v "$PWD":/workspace -w /workspace \
  -e SPEED="$SPEED" -e TAG="$TAG" -e FRONT="$FRONT" -e LEAD="${LEAD:-200}" \
  -e AEB_ARGS="${AEB_ARGS:-}" -e CHASE="${CHASE:-}" rcf-front-dev:latest bash -c '
  source /opt/ros/humble/setup.bash
  source ros2_ws/install/setup.bash
  L=outputs/carla
  ros2_ws/install/rcf_ego_motion/lib/rcf_ego_motion/ego_motion_node --ros-args \
    --params-file $L/ego_motion_carla.yaml -p use_sim_time:=false > $L/${TAG}_ego.log 2>&1 &
  P1=$!
  ros2_ws/install/rcf_tracker/lib/rcf_tracker/tracker_node --ros-args -p ego_front_x:=$FRONT > $L/${TAG}_tracker.log 2>&1 &
  P2=$!
  # AEB_ARGS: extra aeb_node parameters (e.g. "-p use_required_decel:=false"); CHASE: chase-camera directory
  ros2_ws/install/rcf_aeb_demo/lib/rcf_aeb_demo/aeb_node ${AEB_ARGS:+--ros-args $AEB_ARGS} > $L/${TAG}_aeb.log 2>&1 &
  P3=$!
  sleep 3
  python tools/carla/sim_driver.py --scenario stopped_lead --objects-from-gt --no-sensors --realtime \
    --speed "$SPEED" --lead-distance "$LEAD" --duration 40 --out $L/${TAG}.json \
    --params-out $L/ego_motion_carla_check.yaml ${CHASE:+--chase-cam $CHASE} > $L/${TAG}_driver.log 2>&1 || echo "DRIVER FAILED (see $L/${TAG}_driver.log)"
  for P in $P3 $P2 $P1; do kill -TERM $P 2>/dev/null || true; done
  sleep 1; kill -9 $P3 $P2 $P1 2>/dev/null || true
  python tools/carla/plot_scenario.py --run $L/${TAG}.json' 2>&1 \
  | grep -v -E "^(==========|== CUDA ==)$|NVIDIA|CUDA Version|license|License|container image|conv$|enience|docs.nvidia|Use the|^$"
