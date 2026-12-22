# RCF-Front

**Degradation-aware camera + 4D radar fusion with vehicle-dynamics ego-motion**: deployed as a C++ ROS 2 + TensorRT pipeline and validated through real-data replay and CARLA closed-loop SIL.

[![docs](https://github.com/Pratheswaran/rcf-front/actions/workflows/docs.yml/badge.svg)](https://github.com/Pratheswaran/rcf-front/actions/workflows/docs.yml) · **[Engineering docs](https://pratheswaran.github.io/rcf-front)** (requirements, ODD, ADRs, traceability)

> 🚧 **Status:** Week 1 of 14, project scaffolding. Target v1.0: April 2027.

## What this project demonstrates
- Front-sensor ADAS perception (camera + 4D radar), the production AEB/ACC sensor set
- Radar Doppler ego-motion compensation and online misalignment estimation from vehicle CAN data
- Reliability-gated fusion with a runtime safety monitor and degraded modes
- Embedded-style deployment: TensorRT FP16/INT8 under enforced latency and memory budgets
- Safety engineering artifacts: requirements traceability (sphinx-needs), SOTIF triggering conditions, ISO/PAS 8800-style data documentation, GSN safety case

## Repository layout
| Path | Contents |
|---|---|
| `docs/` | Requirements, architecture, safety analysis, verification reports, ADRs |
| `ros2_ws/src/` | C++ ROS 2 nodes (ego-motion, radar preproc, TensorRT fusion, tracker, safety monitor) |
| `perception/` | Python research package: datasets, models, corruptions, export |
| `tools/` | Data pipeline, profiling and CARLA utilities |
| `scenarios/` | OpenSCENARIO test scenarios |
| `docker/` | Reproducible dev and runtime images |

## License
Code: Apache-2.0. Datasets and derived weights keep their own non-commercial licenses; see `NOTICE`.
