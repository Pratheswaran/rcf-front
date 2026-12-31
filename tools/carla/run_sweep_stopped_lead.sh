#!/usr/bin/env bash
# Stopped-lead speed sweep (FMVSS 127 range) x brake-model variants (ADR-0020 sensitivity), object level.
# CARLA starts once; tracker_node and aeb_node restart for every run (no state carried over).
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${OUT:-outputs/carla/sweep}
REQ=${REQ:-true}
mkdir -p "$OUT"
FRONT=$(python3 -c "import json; print(json.load(open('outputs/carla/sim_driver.json'))['geometry'].get('front_bumper_from_base_m', 3.84))" 2>/dev/null || echo 3.84)
docker rm -f carla >/dev/null 2>&1 || true
docker run -d --rm --name carla --gpus all --net=host --ipc=host \
  -e NVIDIA_DRIVER_CAPABILITIES=all carlasim/carla:0.9.16 \
  bash CarlaUE4.sh -RenderOffScreen -nosound -quality-level=Low >/dev/null
trap 'docker stop carla >/dev/null 2>&1 || true' EXIT

docker run --rm --net=host --ipc=host --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -e PYTHONPATH=/workspace/perception -v "$PWD":/workspace -w /workspace \
  -e FRONT="$FRONT" -e OUT="$OUT" -e REQ="$REQ" -e SPEEDS="${SPEEDS:-20 30 40 50 60 70 80}" -e VARIANTS="${VARIANTS:-nominal slow weak}" \
  -e UNC="${UNC:-0.0015}" rcf-front-dev:latest bash -c '
  source /opt/ros/humble/setup.bash; source ros2_ws/install/setup.bash
  L=outputs/carla; S=$OUT
  for VAR in $VARIANTS; do
    case $VAR in nominal) TAU=0.2; AMAX=9.5;; slow) TAU=0.3; AMAX=9.5;; weak) TAU=0.2; AMAX=8.0;; esac
    for KPH in $SPEEDS; do
      V=$(python3 -c "print(round($KPH/3.6, 3))")
      LEAD=$(python3 -c "print(round(150 + 12*$V))")
      TAG=${VAR}_${KPH}kph
      ros2_ws/install/rcf_ego_motion/lib/rcf_ego_motion/ego_motion_node --ros-args \
        --params-file $L/ego_motion_carla.yaml > $S/${TAG}_ego.log 2>&1 &
      P1=$!
      ros2_ws/install/rcf_tracker/lib/rcf_tracker/tracker_node --ros-args -p ego_front_x:=$FRONT > $S/${TAG}_tracker.log 2>&1 &
      P2=$!
      ros2_ws/install/rcf_aeb_demo/lib/rcf_aeb_demo/aeb_node --ros-args -p ego_front_x:=$FRONT \
        -p use_required_decel:=$REQ -p path_curv_unc:=$UNC > $S/${TAG}_aeb.log 2>&1 &
      P3=$!
      sleep 3
      python tools/carla/sim_driver.py --scenario stopped_lead --objects-from-gt --no-sensors --realtime \
        --speed $V --lead-distance $LEAD --brake-tau $TAU --brake-max $AMAX --duration 60 \
        --out $S/${TAG}.json --params-out $S/ego_motion_check.yaml > $S/${TAG}_driver.log 2>&1 \
        || echo "DRIVER FAILED $TAG"
      for P in $P3 $P2 $P1; do kill -TERM $P 2>/dev/null || true; done
      sleep 1; kill -9 $P3 $P2 $P1 2>/dev/null || true
      python -c "import json; r=json.load(open(\"$S/${TAG}.json\"))[\"stopped_lead\"]; print(\"$TAG\", \"COLLISION at %s m/s\" % r[\"impact_speed_mps\"] if r[\"collision\"] else \"stopped %.2f m short\" % r[\"final_gap_m\"], \"| test speed\", r.get(\"test_speed_at_fcw_kph\"))" || true
    done
  done
  python tools/carla/sweep_summary.py $S' 2>&1 \
  | grep -v -E "^(==========|== CUDA ==)$|NVIDIA|CUDA Version|license|License|container image|conv$|enience|docs.nvidia|Use the|^$"
