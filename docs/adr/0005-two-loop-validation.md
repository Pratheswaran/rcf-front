# ADR-0005: Two validation loops (real-data replay + CARLA closed loop)

- **Status:** Accepted
- **Date:** 2026-12-22

## Context
A perception model trained on real data does not transfer to CARLA imagery
without a large domain gap. Real data, however, cannot be used to test
closed-loop behaviour such as braking.

## Decision
- **Open-loop replay** of real recordings through the full ROS 2 graph measures perception accuracy and timing.
- **Closed-loop CARLA SIL** with a CARLA-fine-tuned model variant measures system behaviour: tracking, monitoring, degraded modes and the demo AEB function.

## Consequences
- Each KPI states which loop it comes from.
- CARLA results are never presented as real-world perception accuracy.

## Alternatives considered
- **CARLA only:** rejected; says nothing about real-world accuracy.
- **Replay only:** rejected; cannot evaluate closed-loop behaviour or rare scenarios.
