# ADR-0009: Rebalance disk budget: Docker 20 → 25 GB, MCAP bags 15 → 10 GB

- **Status:** Accepted
- **Date:** 2026-12-22

## Context
The first run of `tools/data/disk_budget_check.py` found Docker at 53.3 GB against a
20 GB budget. Pruning dangling images and the whole build cache brought it to 22.0 GB.
The remaining space is the dev image itself (`rcf-front-dev:latest`: 21.8 GB on disk,
7.4 GB compressed content): CUDA 13.0 devel base + ROS 2 Humble + PyTorch 2.14 (cu130).
Measurements from Week 2 show MCAP replay bags are small (34 MB for a 19 s scene),
so the 15 GB rolling bag budget is generous.

## Decision
- Docker budget: 20 → 25 GB (fits the dev image plus a small margin for one rebuild).
- MCAP replay bags: 15 → 10 GB (still about 300 scenes at the measured size).
- Total planned budget stays at about 167 GB; the 15 GB free-space guard is unchanged.
- Prune after every image rebuild: `docker image prune -f && docker builder prune -a -f`.

## Consequences
- A rebuild needs temporary space for a second image; check `make disk-check` first.
- The Week 13 runtime image (`Dockerfile.runtime`) must be slim (no CUDA devel, no PyTorch)
  so dev + runtime fit in 25 GB.

## Alternatives considered
- **Slim the dev image now** (CUDA runtime base, CPU-only extras): rejected for now; TensorRT
  and CUDA plugin builds in Week 9 need the devel toolchain.
- **Keep 20 GB and accept the warning:** rejected; a budget that is always red stops being useful.

## Addendum (2026-12-29, Week 9): TensorRT in the dev image
- **Measured:** adding TensorRT 11.5 (C++ headers and libraries, ONNX parser, `trtexec`, Python bindings)
  and `onnxscript` grew `rcf-front-dev:latest` from 21.8 GB to **26.9 GB**.
- **Measurement fix:** `disk_budget_check.py` added the full build-cache size to the image size, but build-cache
  entries that point to the image's own layers are the same bytes on disk (46.5 GB reported, 27.1 GB real).
  It now counts images, containers and volumes plus only the reclaimable part of the build cache.
- **Decision:** Docker budget 25 -> **29 GB**; MCAP replay bags 10 -> **6 GB** (36 MB per scene measured:
  about 160 scenes). Total planned budget unchanged.
- **Consequence:** the slim runtime image (Week 13) matters more; TensorRT runtime-only libraries
  (`libnvinfer-lean`/dispatch) are an option there.
