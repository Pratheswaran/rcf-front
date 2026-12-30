# RCF-Front

**Degradation-aware camera + radar fusion with vehicle-dynamics ego-motion**: front-sector ADAS perception built the way a Tier 1 team would build it, from requirements to embedded deployment, validated on real data and in closed-loop simulation.

[![docs](https://github.com/Pratheswaran/rcf-front/actions/workflows/docs.yml/badge.svg)](https://github.com/Pratheswaran/rcf-front/actions/workflows/docs.yml) [![cpp](https://github.com/Pratheswaran/rcf-front/actions/workflows/cpp.yml/badge.svg)](https://github.com/Pratheswaran/rcf-front/actions/workflows/cpp.yml) · **[Engineering docs](https://pratheswaran.github.io/rcf-front)** (requirements, ODD, ADRs, test spec, traceability, verification reports)

> **Status (Dec 30, 2026): release v0.3.** Perception model frozen (v0.2); **whole C++ / ROS 2 chain running on replayed real data: ego motion -> radar -> TensorRT fusion -> tracker -> AEB demo, supervised by a C++ safety monitor** (Weeks 8-11), with a false-activation replay campaign on all 150 validation drives and a fault-injection campaign for the monitor. Next: CARLA closed-loop tests. Target v1.0: April 2027.

![Demo: nuScenes validation drive scene-0103](docs/assets/demo_scene-0103.gif)

*Validation drive (never seen in training). Left: front camera, predicted 3D boxes (colour = class) and ground truth (dashed). Right: bird's-eye view with radar points, velocity arrows and speeds. Ego speed from vehicle CAN.*

## Results so far
| Area | KPI | Target | Achieved |
|---|---|---|---|
| Detection (nuScenes front zone, 6,019 val frames) | mAP, centre-distance | beat both single sensors | **0.376** (camera 0.189, radar 0.121) |
| Vulnerable road users | pedestrian + cyclist recall @ 0.1 FP/frame | beat both single sensors | **0.308** (camera 0.194, radar 0.118) |
| Sensor loss | camera or radar completely lost | no worse than the remaining sensor alone | **met** via health monitor + single-sensor fallback (REQ_SYS_017) |
| Uncertainty | 90 % position radius, coverage per class x range | >= 88 % in every cell | 89.8 % mean, **5 of 12 cells below** (REQ_SYS_011 open) |
| **Deployment** | TensorRT mixed-FP16 engine, mAP loss vs FP32 | <= 1.0 pt (REQ_SYS_003) | **0.03 pt** (0.3760 vs 0.3762); deployed chain about 0.6 pt (estimated) |
| **Inference** | TensorRT engine, batch 1, RTX 4060 Laptop | - | **3.5 ms** (PyTorch FP32 13.4 ms) |
| **C++ perception chain** | image + radar -> detections, `fusion_trt` node on replay | 30 ms node budget | **24.1 ms median / 27.9 ms p99**; detections identical to Python (1,579/1,579) |
| **Tracking** (held-out half of validation, 2 Hz) | false positives vs raw detections | fewer false alarms | **-45 %** (MOTA 0.367 vs MODA 0.363); C++ tracker = Python to 2.4e-12 |
| **Safety monitor** (C++ node, fault-injected replays) | sensor fault reported within 300 ms (REQ_SYS_002) | 7 fault types | **6 of 7** (black 142 ms, blur 42, glare 43, camera stream stop 215, frozen image 143, radar stream stop 177); **50 % lens blockage not detected**; 0 false alarms on the healthy drive |
| **Degraded mode -> AEB** (REQ_SYS_015) | no autonomous braking on degraded perception | warnings only | monitor off: 2 of 3 faults made the AEB **brake without a warning**; monitor on: **0 brakings**, warnings kept (one drive) |
| **AEB demo, replay campaign** | warnings / brakings on 150 real drives without collisions (35 min above 10 km/h) | - | 3 / 2 with the campaign node; **1 / 1 after ignoring oncoming objects** (exploratory, see Week 10 report) |
| Ego speed | wheel odometry vs reference | RMSE <= 0.1 m/s | 0.081 m/s (nuScenes-mini) |
| Doppler compensation | stationary-target residual | <= 0.1 m/s | **0.087 m/s** (dataset's own: 0.183) |
| Radar misalignment | injected offsets +/-3 deg | <= 0.3 deg in 30 s | converged in 0.1-8.3 s |

Metrics are front-zone only and **not** comparable to the nuScenes leaderboard. Laptop GPU, not an automotive SoC. Details, limitations and the negative results are in the [verification reports](https://pratheswaran.github.io/rcf-front).

## Engineering highlights
- **Safety monitor tested by fault injection, with predictions written first:** 7 fault types injected into a real drive and replayed through the C++ monitor; the first campaign met the 300 ms requirement in **3 of 7** cases, exactly as predicted, with the causes understood (a debounced watchdog, radar points kept 0.5 s after the radar stopped, no check across frames). Thresholds for the fixes came from **419,000 measured sensor gaps** (the recordings drop camera frames, so the 200 ms in the requirement would have fired about 9 times per hour: requirement changed with evidence, ADR-0013). After the fixes: **6 of 7**, every latency inside its predicted range. Wired to the AEB demo: without the monitor, degraded inputs made the AEB brake without warning; with it, warnings only
- **False-activation replay campaign:** the whole C++ chain (camera + radar -> TensorRT fusion -> tracker -> AEB demo) replayed on all 150 nuScenes validation drives, C++ = Python on every frame; every activation inspected with camera views and the AEB's target; two causes found (pedestrian position error; the curved path reaching oncoming cars); one fix **rejected with evidence** (lateral prediction), one adopted (ignore oncoming, within FMVSS 127 scope) and re-verified in C++
- **Numerical defect found by scale:** the C++ tracker matched Python on 3 scenes but diverged on 1 track of 5,000 on 20; root cause heading sigma points wrapping at +-180 degrees (first hypothesis rejected), fixed in both languages
- **Train/deploy skew audit:** every way the deployed pipeline could see different inputs than training was measured on the full validation set, with a control row that must reproduce training exactly. Found: a plain (non-antialiased) resize costs **pedestrian AP -1.3 pt**; radar referenced to the scan instead of the image costs **-1.96 mAP pt**; a dropped radar feature costs **VRU recall -1.4 pt**; and **the nuScenes keyframe radar is recorded ~36 ms *after* the camera image in 98 % of frames**, so training used radar from the future (causal selection: -0.5 pt). The unfixed radar node would have failed the accuracy requirement while the FP16 engine itself costs 0.03 pt.
- **TensorRT 11 deployment:** strongly typed mixed precision (ModelOpt AutoCast); root-caused wrong FP16 outputs to index arithmetic in FP16 by bisection; engine accepted by mAP on the full validation set, not by output equality ([ADR-0012](docs/adr/0012-fp16-mixed-precision-deployment.md))
- **Verified C++ ports:** every Python step has a C++ twin checked by golden files (synthetic in CI, real data locally): EKF 7e-11, radar features 8e-6, decoder 5e-7, image decode + resize **bit-identical to Pillow** on real images
- **ROS 2 nodes on real-time replay:** ego motion bit-identical to Python; full chain detections identical to Python; documented integration failures (out-of-order messages, DDS cross-talk, plugin dependency, non-deterministic engine)
- **Degradation-aware perception:** 14 SOTIF triggering conditions x 5 severities, robustness matrix, health monitor (1.8 % false alarms) with single-sensor fallback, split-conformal uncertainty
- **Vehicle dynamics:** wheel-radius calibration, bicycle-model EKF, lever-arm-correct radar ego-velocity, online misalignment estimation, CAN-vs-radar consistency monitor; dead-reckoning quality linked to detection accuracy (-0.1 mAP pt)
- **Honest validation:** pre-registered feasibility tests with controls; rejected and inconclusive ideas, failed requirements and disproved hypotheses are documented, not hidden
- **Requirements-driven:** system requirements with sphinx-needs traceability to tests and reports; ADRs for every significant decision

## Reproduce
```bash
make docker-build                                                    # dev image (CUDA 13, ROS 2 Humble, PyTorch)
make docker-run CMD="python tools/train/train_bev.py --model fusion --flip 0.5 --balance"
make docker-run CMD="python tools/demo/render_drive.py --scene scene-0103"
tools/export/autocast_fp16.sh fp16conv                               # ONNX -> mixed-FP16 TensorRT engine
make ros-build                                                       # C++ nodes (TensorRT parts need the dev image)
# full C++ chain on a replayed drive, checked against Python (inside the dev container, --gpus all):
#   bash tools/replay/run_fusion_replay.sh outputs/mcap/scene-0061
# safety monitor fault-injection campaign (7 fault types, latency vs 300 ms, C++ = Python):
#   bash tools/replay/run_fault_campaign.sh outputs/mcap/scene-0061
```
Dataset access (nuScenes + CAN bus expansion) and cache building: see the [data docs](https://pratheswaran.github.io/rcf-front).

## Repository layout
| Path | Contents |
|---|---|
| `docs/` | Requirements, architecture, safety analysis, verification reports, ADRs |
| `perception/` | Python research package: data, ego-motion, models, training, evaluation |
| `tools/` | Data pipeline, ego-motion studies, training, evaluation and skew studies, ONNX/TensorRT export, replay checks |
| `ros2_ws/src/` | C++ ROS 2 nodes: `rcf_ego_motion`, `rcf_radar_preproc`, `rcf_fusion_trt`, `rcf_tracker`, `rcf_aeb_demo`, `rcf_safety_monitor`; messages in `rcf_msgs` |
| `docker/` | Reproducible dev image |

## License
Code: Apache-2.0. Datasets and derived weights keep their own non-commercial licenses; see `NOTICE`.
