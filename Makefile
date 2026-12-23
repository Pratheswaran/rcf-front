.RECIPEPREFIX = >
.PHONY: help docs docs-open docs-clean

VENV ?= .venv
SPHINX = $(VENV)/bin/sphinx-build

help:
> @echo "make docs       - build the engineering docs (warnings are errors)"
> @echo "make docs-open  - build and open the docs in the browser"
> @echo "make docs-clean - delete the built docs"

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
