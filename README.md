# RCF-Front

**Degradation-aware camera + radar fusion with vehicle-dynamics ego-motion**: front-sector ADAS perception built the way a Tier 1 team would build it, from requirements to embedded deployment, validated on real data and in closed-loop simulation.

[![docs](https://github.com/Pratheswaran/rcf-front/actions/workflows/docs.yml/badge.svg)](https://github.com/Pratheswaran/rcf-front/actions/workflows/docs.yml) [![cpp](https://github.com/Pratheswaran/rcf-front/actions/workflows/cpp.yml/badge.svg)](https://github.com/Pratheswaran/rcf-front/actions/workflows/cpp.yml) · **[Engineering docs](https://pratheswaran.github.io/rcf-front)** (requirements, ODD, ADRs, test spec, traceability, verification reports)

> **Status (Dec 2026):** perception model complete on nuScenes (Weeks 4-5); release v0.1 (ego-motion) tagged. Next: corruption library and reliability-gated fusion, then C++ ROS 2 + TensorRT deployment. Target v1.0: April 2027.

![Demo: nuScenes validation drive scene-0103](docs/assets/demo_scene-0103.gif)

*Validation drive (never seen in training). Left: front camera, predicted 3D boxes (colour = class) and ground truth (dashed). Right: bird's-eye view with radar points, velocity arrows and speeds. Ego speed from vehicle CAN.*

## Results so far
| Area | KPI | Target | Achieved |
|---|---|---|---|
| Detection (nuScenes front zone, 6,019 val frames) | mAP, centre-distance | beat both single sensors | **0.363** (camera 0.189, radar 0.121) |
| Vulnerable road users | pedestrian + cyclist recall @ 0.1 FP/frame | beat both single sensors | **0.312** (camera 0.194, radar 0.118) |
| Localisation | car position error | report | **0.43 m** (camera 0.75 m) |
| Inference | GPU forward + decode, batch 1, RTX 4060 Laptop | 30 ms node budget | **10 ms median** (PyTorch bf16; TensorRT pending) |
| Ego speed | wheel odometry vs reference | RMSE <= 0.1 m/s | 0.081 m/s (nuScenes-mini) |
| Doppler compensation | stationary-target residual | <= 0.1 m/s | **0.087 m/s** (dataset's own: 0.183) |
| Radar misalignment | injected offsets +/-3 deg | <= 0.3 deg in 30 s | converged in 0.1-8.3 s |

Metrics are front-zone only and **not** comparable to the nuScenes leaderboard. Details, limitations and the negative results are in the [verification reports](https://pratheswaran.github.io/rcf-front).

## Engineering highlights
- **Requirements-driven:** 16 system requirements with sphinx-needs traceability to tests and reports
- **Data pipeline:** stream-and-prune ingestion of full nuScenes (45 GB downloaded instead of 293 GB) into a 3.1 GB sharded cache
- **Vehicle dynamics:** wheel-radius calibration, bicycle-model EKF, lever-arm-correct radar ego-velocity, online misalignment estimation, CAN-vs-radar consistency monitor
- **Honest validation:** pre-registered feasibility tests with controls; two attractive ideas (slip-based and camera-based wet-road detection) were rejected or flagged inconclusive, and the reasons are documented (tyre-temperature confound; only two independent rainy days in the dataset)
- **Embedded constraints:** every model trained and run within an 8 GB laptop GPU (peak 2.3 GB)

## Reproduce
```bash
make docker-build                                                    # dev image (CUDA 13, ROS 2 Humble, PyTorch)
make docker-run CMD="python tools/train/train_bev.py --model fusion --flip 0.5 --balance"
make docker-run CMD="python tools/demo/render_drive.py --scene scene-0103"
```
Dataset access (nuScenes + CAN bus expansion) and cache building: see the [data docs](https://pratheswaran.github.io/rcf-front).

## Repository layout
| Path | Contents |
|---|---|
| `docs/` | Requirements, architecture, safety analysis, verification reports, ADRs |
| `perception/` | Python research package: data, ego-motion, models, training, evaluation |
| `tools/` | Data pipeline, ego-motion studies, training, demo renderer |
| `ros2_ws/src/` | C++ ROS 2 nodes (planned: ego-motion, radar preproc, TensorRT fusion, tracker, safety monitor) |
| `docker/` | Reproducible dev image |

## License
Code: Apache-2.0. Datasets and derived weights keep their own non-commercial licenses; see `NOTICE`.
