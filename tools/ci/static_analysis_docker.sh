#!/usr/bin/env bash
# Run tools/ci/static_analysis.sh locally in a throw-away dev container, the same way CI does (Week 13).
# The repository is mounted READ-ONLY at /workspace: the container installs clang-tidy and cppcheck as root, builds
# into /tmp inside the container, and writes only the log to /out (outputs/static_analysis.log, owned by you).
# Example (host): bash tools/ci/static_analysis_docker.sh
set -eu
REPO=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$REPO/outputs"
docker run --rm -v "$REPO:/workspace:ro" -v "$REPO/outputs:/out" -w /workspace \
  -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" rcf-front-dev:latest bash -c '
  set -e
  apt-get update -qq >/dev/null && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq clang-tidy cppcheck >/dev/null
  source /opt/ros/humble/setup.bash
  colcon --log-base /tmp/sa/log build --base-paths /workspace/ros2_ws/src --build-base /tmp/sa/build \
    --install-base /tmp/sa/install --cmake-args -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    2>&1 | grep -E "^Summary|Failed" || true
  rc=0
  BUILD_BASE=/tmp/sa/build LOG=/out/static_analysis.log bash tools/ci/static_analysis.sh || rc=$?
  chown "$HOST_UID:$HOST_GID" /out/static_analysis.log
  exit $rc'
