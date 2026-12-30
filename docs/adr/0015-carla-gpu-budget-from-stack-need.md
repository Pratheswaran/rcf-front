# ADR-0015: CARLA GPU budget of 5 GB, derived from the stack's 1.5 GB requirement; camera stays 1600x900

- **Status:** Accepted (supersedes decision 2 of ADR-0014)
- **Date:** 2026-12-30

## Context
ADR-0014 set a 4 GB GPU budget for CARLA after measuring the bare Town04 map (about 2.85 GB). The first
native ROS 2 runs (`tools/carla/ros2_smoke.sh`: Town04, synchronous 20 Hz, hero ego vehicle with front
camera and radar, autopilot, 90 simulated seconds) used more (idle GPU 218 MiB of 8,188 MiB):

| Setup | Total GPU memory used | CARLA (approx.) | Real-time factor |
|---|---|---|---|
| Town04 loaded, idle, asynchronous | about 3,070 MiB | 2.85 GB | n/a |
| Ego + sensors, camera 1600x900 (3 runs) | 4,471 / 4,456 / 4,485 MiB | about 4.25 GB | 3.2-3.6 |
| Ego + sensors, camera 800x448 (1 run) | 4,398 MiB | about 4.18 GB | 3.9 |

Rendering the camera at the network's input size saved only about 70 MiB; the prediction (3.0-3.6 GB)
was wrong. The roughly 1.4 GB added by the running scenario is not explained by the camera; its source is
not measured. The 4 GB in ADR-0014 was not derived from any need.

## Decision
1. CARLA's GPU budget is **5 GB, measured in the full scenario configuration**, derived from the need:
   8 GB GPU minus the deployed stack's 1.5 GB (REQ_SYS_014) leaves 6.5 GB, and at least 1.5 GB stays as
   margin for the display and decoding peaks.
2. The CARLA camera renders at **1600x900** (64 degree field of view), like the nuScenes front camera.
   The image then takes the same path as real data: JPEG, then the pipeline's own antialiased resize to
   800x448, on which the safety monitor thresholds were calibrated. Rendering at 800x448 would change
   image sharpness for about 70 MiB of saving.
3. Closed-loop runs record the GPU memory of the deployed stack, which verifies REQ_SYS_014 (the Week 9
   report lists the full process footprint as not yet measured).

## Consequences
- Measured headroom: 8,188 - 4,485 = 3,703 MiB free during a scenario, enough for the 1.5 GB stack.
- A scenario that pushes CARLA above 5 GB needs a new measurement and decision.
- The source of the scenario-time memory growth stays an open item; it does not change this decision.

## Alternatives considered
- **Camera at 800x448:** rejected; negligible memory saving, and a different image path from real data.
- **Keep 4 GB and cut scenario content (no traffic manager, fewer sensors):** rejected; the budget had no
  basis in the stack's needs, and the scenarios need traffic and both sensors.
