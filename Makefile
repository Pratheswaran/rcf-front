.RECIPEPREFIX = >
.PHONY: help docs docs-open docs-clean

VENV ?= .venv
SPHINX = $(VENV)/bin/sphinx-build

help:
> @echo "make docs       - build the engineering docs (warnings are errors)"
> @echo "make docs-open  - build and open the docs in the browser"
> @echo "make docs-clean - delete the built docs"
> @echo "make ros-build  - colcon build the ROS 2 C++ workspace (in the dev container)"
> @echo "make ros-test   - build + run the C++ unit tests (golden-output equivalence)"

docs:
> $(SPHINX) -E -W --keep-going -b html docs docs/_build/html

docs-open: docs
> xdg-open docs/_build/html/index.html

docs-clean:
> rm -rf docs/_build

# ---- Docker dev environment ----
IMAGE ?= rcf-front-dev:latest
DOCKER_RUN = docker run --rm --gpus all --ipc=host \
  --user $$(id -u):$$(id -g) -e HOME=/tmp \
  -e PYTHONPATH=/workspace/perception -e MPLBACKEND=Agg \
  -v $(CURDIR):/workspace -v $(HOME)/datasets:/datasets:ro -w /workspace
.PHONY: docker-build docker-shell docker-run docker-check test

docker-build:
> docker build -f docker/Dockerfile.dev -t $(IMAGE) .

docker-shell:
> $(DOCKER_RUN) -it $(IMAGE) bash

docker-run:
> $(DOCKER_RUN) $(IMAGE) bash -c '$(CMD)'

test:
> $(DOCKER_RUN) $(IMAGE) bash -c 'cd perception && python -m pytest -q'

docker-check:
> $(DOCKER_RUN) $(IMAGE) bash -c 'source /opt/ros/humble/setup.bash && echo "ROS_DISTRO=$$ROS_DISTRO" && python -c "import torch; print(\"torch\", torch.__version__, \"| CUDA:\", torch.cuda.is_available(), \"|\", torch.cuda.get_device_name(0))" && python -c "from nuscenes.nuscenes import NuScenes; n = NuScenes(\"v1.0-mini\", \"/datasets/nuscenes\", verbose=False); print(\"nuScenes-mini scenes:\", len(n.scene))"'

# ---- Data extraction (writable datasets mount, stdin attached for pipes) ----
DOCKER_RUN_RW = docker run --rm -i --user $$(id -u):$$(id -g) -e HOME=/tmp \
  -e PYTHONPATH=/workspace/perception \
  -v $(CURDIR):/workspace -v $(HOME)/datasets:/datasets_rw -w /workspace
.PHONY: docker-run-rw
docker-run-rw: disk-check
> $(DOCKER_RUN_RW) $(IMAGE) bash -c '$(CMD)'

# ---- Disk budget guard (runs before every writable data job) ----
.PHONY: disk-check
disk-check:
> python3 tools/data/disk_budget_check.py

# ---- ROS 2 C++ workspace (colcon) ----
.PHONY: ros-build ros-test ros-clean
ROS_ENV = source /opt/ros/humble/setup.bash && cd ros2_ws

ros-build:
> $(DOCKER_RUN) $(IMAGE) bash -c '$(ROS_ENV) && colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release'

ros-test: ros-build
> $(DOCKER_RUN) $(IMAGE) bash -c '$(ROS_ENV) && colcon test --event-handlers console_direct+ && colcon test-result --verbose'

ros-clean:
> rm -rf ros2_ws/build ros2_ws/install ros2_ws/log

.PHONY: replay-ego
replay-ego:
> $(DOCKER_RUN) $(IMAGE) bash -c 'bash tools/replay/run_ego_motion_replay.sh $(BAG) $(RATE)'

.PHONY: replay-radar
replay-radar:
> $(DOCKER_RUN) $(IMAGE) bash -c 'bash tools/replay/run_radar_preproc_replay.sh $(BAG) $(RATE)'

.PHONY: replay-radar-features
replay-radar-features:
> $(DOCKER_RUN) $(IMAGE) bash -c 'bash tools/replay/run_radar_features_replay.sh $(BAG) $(RATE)'
