#!/usr/bin/env bash
# First live run of the production pipeline on CARLA:
# CARLA -> adapter -> radar_preproc -> fusion_trt, sim driver -> ego_motion; traffic in the neighbouring lanes.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=outputs/carla
mkdir -p "$OUT"; rm -f "$OUT/gpu_processes.csv"
[ -f "$OUT/ego_motion_carla.yaml" ] || { echo "run tools/carla/run_sim_driver.sh first"; exit 1; }
docker rm -f carla >/dev/null 2>&1 || true
docker run -d --rm --name carla --gpus all --net=host --ipc=host \
  -e NVIDIA_DRIVER_CAPABILITIES=all carlasim/carla:0.9.16 \
  bash CarlaUE4.sh -RenderOffScreen -nosound -quality-level=Low --ros2 >/dev/null
( while sleep 2; do nvidia-smi --query-compute-apps=process_name,used_memory --format=csv,noheader \
    | sed "s/^/$(date +%s),/" >> "$OUT/gpu_processes.csv"; done ) &
GPU_LOG=$!
trap 'kill $GPU_LOG 2>/dev/null || true; docker logs carla > "$OUT/carla_server.log" 2>&1 || true; docker stop carla >/dev/null 2>&1 || true' EXIT

docker run --rm --gpus all --net=host --ipc=host --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -e PYTHONPATH=/workspace/perception -v "$PWD":/workspace -w /workspace \
  -e DUR="${DUR:-60}" -e TRAFFIC="${TRAFFIC:-8}" -e TRAFFIC_SPEED="${TRAFFIC_SPEED:-10}" \
  -e ENGINE="${ENGINE:-checkpoints/engines/rcf_fusion_v0.2_fp16conv.plan}" rcf-front-dev:latest bash -c '
  source /opt/ros/humble/setup.bash
  source ros2_ws/install/setup.bash
  L=outputs/carla
  ros2_ws/install/rcf_ego_motion/lib/rcf_ego_motion/ego_motion_node --ros-args \
    --params-file $L/ego_motion_carla.yaml -p use_sim_time:=true > $L/ego_node.log 2>&1 &
  P1=$!
  python tools/carla/carla_adapter_node.py --ros-args -p use_sim_time:=true > $L/adapter.log 2>&1 &
  P2=$!
  ros2_ws/install/rcf_radar_preproc/lib/rcf_radar_preproc/radar_preproc_node --ros-args \
    -p reference:=camera -p use_sim_time:=true > $L/radar_preproc.log 2>&1 &
  P3=$!
  ros2_ws/install/rcf_fusion_trt/lib/rcf_fusion_trt/fusion_trt_node --ros-args -p engine:="$ENGINE" \
    -p use_sim_time:=true --params-file ros2_ws/src/rcf_fusion_trt/config/uncertainty.yaml > $L/fusion.log 2>&1 &
  P4=$!
  python tools/carla/pipeline_check.py > $L/pipeline_check.log 2>&1 &
  P5=$!
  sleep 6
  python tools/carla/sim_driver.py --duration "$DUR" --traffic "$TRAFFIC" --traffic-speed "$TRAFFIC_SPEED" --realtime \
    --params-out $L/ego_motion_carla_check.yaml > $L/sim_driver.log 2>&1 || echo "DRIVER FAILED (see $L/sim_driver.log)"
  sleep 2
  kill -TERM $P5; wait $P5 || true
  for P in $P4 $P3 $P2 $P1; do kill -TERM $P 2>/dev/null || true; done
  sleep 2; kill -9 $P4 $P3 $P2 $P1 2>/dev/null || true
  echo "== traffic"; python -c "import json; print(json.load(open(\"$L/sim_driver.json\")).get(\"traffic\"))"
  echo "== adapter"; cat $L/adapter_stats.json
  echo "== pipeline"; cat $L/pipeline_check.json
  echo "== fusion log (last lines)"; tail -3 $L/fusion.log' 2>&1 \
  | grep -v -E "^(==========|== CUDA ==)$|NVIDIA|CUDA Version|license|License|container image|conv$|enience|docs.nvidia|Use the|^$"
kill $GPU_LOG 2>/dev/null || true
echo "== GPU memory per process (max MiB during the run)"
awk -F', *' '{gsub(/ MiB/,"",$3); if ($3+0 > m[$2]) m[$2] = $3+0} END {for (k in m) printf "  %-60s %6d MiB\n", k, m[k]}' "$OUT/gpu_processes.csv"
