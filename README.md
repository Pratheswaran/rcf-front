# RCF-Front

**Camera + radar fusion for forward collision warning and emergency braking, built the way a Tier 1 team builds it:** requirements and a safety analysis first, a Python reference, a C++ / ROS 2 / TensorRT production chain verified against it, a runtime safety monitor, and validation on real drives and in closed-loop CARLA simulation, with the failures kept in.

[![docs](https://github.com/Pratheswaran/rcf-front/actions/workflows/docs.yml/badge.svg)](https://github.com/Pratheswaran/rcf-front/actions/workflows/docs.yml) [![cpp](https://github.com/Pratheswaran/rcf-front/actions/workflows/cpp.yml/badge.svg)](https://github.com/Pratheswaran/rcf-front/actions/workflows/cpp.yml) · **[Engineering docs](https://pratheswaran.github.io/rcf-front)** · [Safety case (GSN)](https://pratheswaran.github.io/rcf-front/01_safety/safety_case.html) · [SOTIF analysis](https://pratheswaran.github.io/rcf-front/01_safety/sotif_analysis.html) · [DVP&R](https://pratheswaran.github.io/rcf-front/04_verification/dvp_r.html)

> **Status (Dec 31, 2026): release v1.0.** 19 system requirements traced to ASIL-rated safety goals and to tests: **12 passed, 3 partial, 3 failed, 1 planned**. The failed and open ones are listed under [Known limitations](#known-limitations), not hidden.

![Architecture: sensors -> ego motion, radar preprocessing, TensorRT fusion, tracker, AEB demo, supervised by an independent safety monitor](docs/assets/architecture.svg)

![Demo: nuScenes validation drive scene-0103](docs/assets/demo_scene-0103.gif)

*Validation drive (never seen in training). Left: front camera, predicted 3D boxes (colour = class) and ground truth (dashed). Right: bird's-eye view with radar points, velocity arrows and speeds. Ego speed from vehicle CAN.*

![CARLA closed loop: stopped car ahead at 60 km/h; TTC-only staging collides at 23 km/h, the v1.0 logic stops 6.0 m short](docs/assets/aeb_60kph.gif)

*CARLA closed loop, stopped car ahead at 60 km/h: same scenario, car and brake model; only the AEB decision logic differs. Left: TTC-only staging, collision at 23 km/h. Right: v1.0 required-deceleration staging + path gate, stops 6.0 m short. Object level (ground-truth objects through the C++ tracker and AEB nodes); every number from the recorded runs. Rendered in CARLA 0.9.16 (MIT code, CC-BY assets).*

## In 30 seconds
- **Perception that knows when it is degraded:** camera-radar BEV fusion (mAP 0.376 vs 0.189 camera / 0.121 radar) with an independent C++ safety monitor that switches to radar-only or camera-only TensorRT engines on a sensor loss, and to warnings only on degraded input.
- **Production chain, proven equal to the reference:** every C++ node is checked against the Python reference by golden files and on replayed real drives (detections identical 1,579 / 1,579; tracker to 2.4e-12; image pipeline bit-identical to Pillow). TensorRT mixed FP16 costs 0.03 mAP points at 3.5 ms.
- **Closed-loop AEB in CARLA, against FMVSS 127-style tests:** the TTC-only design collided from 50 km/h; required-deceleration staging plus a path-uncertainty gate stop all 21 runs (20-80 km/h, three brake models) and pass the false-activation runs below 0.25 g.
- **Safety engineering as code:** HARA (ASIL C / A goals), SOTIF analysis with 11 known unsafe scenarios, a GSN safety case and a DVP&R generated from the same requirements and tests, all checked in CI, plus clean clang-tidy / cppcheck runs.

## Results
| Area | KPI | Target | Achieved |
|---|---|---|---|
| Detection (nuScenes front zone, 6,019 val frames) | mAP, centre distance | beat both single sensors | **0.376** (camera 0.189, radar 0.121) |
| Vulnerable road users | recall @ 0.1 FP/frame | beat both single sensors | **0.308** (camera 0.194, radar 0.118) |
| Deployment | TensorRT mixed FP16 vs FP32 mAP | <= 1.0 pt loss | **0.03 pt** for the engine; whole deployed chain about 0.6 pt (estimated); engine 3.5 ms (PyTorch 13.4 ms), RTX 4060 Laptop |
| C++ chain on replay | `fusion_trt` node, image + radar -> objects | 30 ms | 24.1 ms median / 27.9 ms p99; identical to Python |
| Sensor loss | camera or radar lost completely | no worse than the other sensor alone | **met**: C++ fallback engines (radar 0.123, camera 0.191 mAP) selected by the monitor |
| Safety monitor | fault reported within 300 ms, 7 fault types | 7 of 7 | **6 of 7** (35-214 ms); 50 % lens blockage detected only after **1.4 s**; no blockage false alarm in 835 real drives |
| Out-of-ODD | speed > 70 km/h or ego motion lost -> unavailable | at once / 200 ms | 28 ms / 201 ms (injected replays) |
| AEB, CARLA stopped lead vehicle | 20-80 km/h, 3 brake models, object level | stop >= 1 m short in 20-70 km/h | **21 of 21**, min gap 3.38 m (TTC-only: collisions from 50 km/h) |
| AEB, CARLA false activation | pass-through and adjacent-lane, 70/80 km/h | no braking >= 0.25 g | **4 of 4**, peak 1.8 m/s2 |
| AEB, real-drive replay | activations on 150 drives without collisions | - | 1 warning / 1 braking in 35 min above 10 km/h (exploratory) |
| Uncertainty | 90 % position radius coverage per class x range | >= 88 % every cell | 89.8 % mean, **5 of 12 cells below** |
| Ego motion | speed RMSE / Doppler residual / misalignment | 0.1 m/s / 0.1 m/s / 0.3 deg | 0.081 / 0.087 m/s / converged in 0.1-8.3 s (nuScenes-mini, offline Python; misalignment estimation not yet in C++) |

Metrics are front-zone only and **not** comparable to the nuScenes leaderboard. Laptop GPU, not an automotive SoC. CARLA results are at object level (ground-truth objects through the real tracker and AEB); simulated perception is reported only as a domain-gap measurement. Details in the [verification reports](https://pratheswaran.github.io/rcf-front).

## Engineering highlights
- **Found by the safety analysis, then built:** the HARA showed that an ASIL C requirement (function off outside the ODD) had never been implemented and that the 80 km/h CARLA runs were outside the ODD; implemented in Python and C++, replay-tested, status recorded as partial.
- **The same path error causes false and late braking:** a CARLA false-activation test on a curved road ended in full braking; measured on 979 real drives, the predicted path is about 4 times worse than assumed; the fix (full braking only for objects confirmed in the path under the measured p90 curvature error) is the only setting that passed both FMVSS-style checks, and was chosen openly.
- **Train/deploy skew audit:** nuScenes keyframe radar is recorded ~36 ms *after* the image in 98 % of frames (training used future radar), and the unfixed radar node would have cost about 2 mAP points while the FP16 engine costs 0.03.
- **Fault injection with predictions written first:** 7 faults injected into a real drive; the first campaign met the 300 ms target in 3 of 7, exactly as predicted; thresholds for the fixes came from 419,000 measured sensor gaps.
- **Data before thresholds:** a blockage threshold that looked safe on 8 drives would have raised false alarms on the full 755; the chosen one gives none in 835 drives.
- **Negative results kept:** grip estimation from wheel slip (rejected: the signal tracks something other than friction), lateral prediction for the AEB (rejected: more activations), wet-road detection (inconclusive: two rain days in the data).

## Safety and verification
| Artifact | Content |
|---|---|
| [HARA](https://pratheswaran.github.io/rcf-front/01_safety/hara.html) | 5 hazardous events; SG_01 no unintended braking >= 0.25 g (**ASIL C**, decomposed into C(C) safety mechanisms + QM(C) learned chain); SG_02 detect in time (ASIL A) |
| [SOTIF analysis](https://pratheswaran.github.io/rcf-front/01_safety/sotif_analysis.html) | 11 known unsafe scenarios: 2 mitigated, 4 accepted with reasons, **5 open**; why a statistical validation target (~3e5 h) is out of reach |
| [GSN safety case](https://pratheswaran.github.io/rcf-front/01_safety/safety_case.html) | generated from the requirements and tests: 14 solutions, **13 undeveloped goals** shown as gaps |
| [DVP&R](https://pratheswaran.github.io/rcf-front/04_verification/dvp_r.html) | 19 requirements with test level, acceptance criterion and result (12 / 3 / 3 / 1) |
| CI | strict docs build, traceability gate, safety case and DVP&R drift checks, C++ build + gtest, clang-tidy + cppcheck |

## Known limitations
- **Not a product:** a demonstration AEB; the HARA values are illustrative and the code was not developed to an ASIL C process.
- **REQ_SYS_002 failed:** a 50 % lens blockage takes 1.4 s to detect (300 ms required); water on the lens is not detected.
- **REQ_SYS_011 / 012 failed:** uncertainty under-covers rare cells (truck/bus 0-15 m: 71 %); blur, low light, blockage and misalignment at severity 3 cost more than 20 % mAP.
- **Radar misalignment estimation (REQ_SYS_007)** now runs in the C++ chain and equals Python on a real drive, but the injected-offset test through the node is still open. The CAN-vs-radar consistency monitor (REQ_SYS_008, ASIL C) runs in C++ and degrades the function on a wheel fault; only slip faults were exercised (one slow drive).
- **Pedestrian localisation** (90 % radius 2-3 m) causes the one remaining nuisance braking in the real-drive campaign.
- **Evidence is small:** under 1 hour of real driving, one CARLA road, one run per scenario cell, 2 Hz camera in the campaign; end-to-end latency (REQ_SYS_001) and whole-stack resources not yet measured.

## Reproduce
```bash
make docker-build                                                     # dev image: CUDA 13, ROS 2 Humble, PyTorch, TensorRT
make docker-run CMD="python tools/train/train_bev.py --model fusion --flip 0.5 --balance"
tools/export/autocast_fp16.sh fp16conv                                # ONNX -> mixed-FP16 TensorRT engine
make ros-build                                                        # C++ nodes
# inside the dev container (--gpus all):
#   bash tools/replay/run_aeb_replay.sh outputs/mcap/scene-0061       # whole C++ chain on a real drive, checked against Python
#   bash tools/replay/run_fault_campaign.sh                           # safety monitor, 7 injected faults
#   bash tools/carla/run_sweep_stopped_lead.sh                        # CARLA closed loop (CARLA server running)
bash tools/ci/static_analysis_docker.sh                               # clang-tidy + cppcheck, as in CI
```
Dataset access (nuScenes + CAN bus expansion) and cache building: see the [data docs](https://pratheswaran.github.io/rcf-front).

## Repository layout
| Path | Contents |
|---|---|
| `docs/` | Item definition, ODD, HARA, SOTIF, safety case, requirements, ICD, test spec, DVP&R, verification reports, ADRs |
| `perception/` | Python reference: data, ego motion, models, training, evaluation, monitor, tracker, AEB |
| `ros2_ws/src/` | C++ ROS 2 nodes: `rcf_ego_motion`, `rcf_radar_preproc`, `rcf_fusion_trt`, `rcf_tracker`, `rcf_aeb_demo`, `rcf_safety_monitor`; messages in `rcf_msgs` |
| `tools/` | Data pipeline, studies, training, export, replay checks, CARLA scenarios, docs generators, CI scripts |
| `docker/` | Reproducible dev image |

## License
Code: Apache-2.0. Datasets and derived weights keep their own non-commercial licenses (nuScenes CC BY-NC-SA 4.0); no data or weights are distributed. See `NOTICE`.
