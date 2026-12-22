# ADR-0003: Native Ubuntu 22.04 with ROS 2 Humble

- **Status:** Accepted
- **Date:** 2026-12-22

## Context
ROS 2 Humble's tier-1 platform is Ubuntu 22.04. CARLA, TensorRT, Nsight Systems
GPU tracing and the NVIDIA Container Toolkit are all first-class on native Linux
and limited under WSL2.

## Decision
Develop on a native Ubuntu 22.04 dual-boot installation with ROS 2 Humble.

## Consequences
- Full access to GPU profiling, Docker GPU passthrough and CARLA rendering.
- ROS 2 Humble reaches end-of-life in 2027; a migration to ROS 2 Jazzy (Ubuntu 24.04) is tracked as backlog.
- The Ubuntu 24.04 upgrade prompt must be declined until that migration is planned.

## Alternatives considered
- **WSL2 on Windows:** rejected; GPU tracing and CARLA rendering are unreliable.
- **ROS 2 Jazzy on Ubuntu 24.04:** newer, but CARLA and parts of the toolchain are better tested on 22.04.
