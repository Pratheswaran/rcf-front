Verification report: camera + radar perception models (Weeks 4-5)
=================================================================

:Data: nuScenes ``v1.0-trainval`` front camera + front radar cache: 28,130 train / 6,019 validation keyframes
       (official split), 5 radar scans accumulated with ego-motion + Doppler compensation
:Zone: 0-50 m, +/-32 deg (front sector, ADR-0001)
:Metric: centre-distance AP at 0.5/1/2/4 m (nuScenes convention, front zone only: **not** comparable to the
         nuScenes leaderboard), ATE (position error) and AVE (velocity error) of true positives, VRU
         recall at <= 0.1 false positives per frame
:Hardware: RTX 4060 Laptop 8 GB, bf16 AMP, batch 8 (camera/fusion) or 16 (radar)
:Reproduce: ``tools/train/train_bev.py --model radar|camera|fusion [--flip 0.5 --balance]``;
            demo ``tools/demo/render_drive.py --scene scene-0103``

Summary
-------

.. list-table::
   :header-rows: 1

   * - Requirement
     - Test
     - Target
     - Result
     - Verdict
   * - :need:`REQ_SYS_009` four classes in zone
     - :need:`TEST_SYS_009`
     - every class detected
     - car 0.679, truck/bus 0.266, pedestrian 0.321, cyclist 0.184 (AP)
     - PASS
   * - :need:`REQ_SYS_010` VRU recall
     - :need:`TEST_SYS_010`
     - fusion > camera and > radar
     - 0.312 vs 0.194 (camera) and 0.118 (radar)
     - PASS (forward zone; corridor pending)

1. Models
---------

All three share one bird's-eye-view (BEV) grid (128 x 128 cells of 0.4 m), one ResNet-style BEV backbone and
one CenterPoint-style head (class heatmaps + box, yaw and velocity regression).

* **Radar-only:** pillar-style point encoder (10 features per point) scattered into the BEV grid.
* **Camera-only:** ResNet-18 (ImageNet) at 448 x 800, Lift-Splat-Shoot with 50 depth bins (1-51 m),
  depth supervised by projected lidar points (lidar used only for training targets).
* **Fusion:** the camera branch receives a **radar depth prior** (radar points projected into the feature
  map as depth-bin hints), and the camera and radar BEV maps are concatenated before the backbone.

2. Results (validation, 6,019 keyframes)
-----------------------------------------

.. list-table::
   :header-rows: 1

   * - Model
     - mAP
     - Car
     - Truck/bus
     - Pedestrian
     - Cyclist
     - VRU recall
     - Car AP@0.5 m
     - Car ATE
     - Car AVE
     - Params / GPU peak
   * - Radar-only
     - 0.121
     - 0.371
     - 0.059
     - 0.055
     - 0.000
     - 0.118
     - 0.221
     - 0.58 m
     - **0.58 m/s**
     - 1.8 M / 1.74 GB
   * - Camera-only
     - 0.189
     - 0.417
     - 0.125
     - 0.153
     - 0.064
     - 0.194
     - 0.116
     - 0.75 m
     - 2.83 m/s
     - 14.8 M / 2.17 GB
   * - Fusion, run A
     - 0.357
     - 0.681
     - 0.237
     - 0.326
     - 0.183
     - 0.309
     - 0.506
     - 0.43 m
     - 0.84 m/s
     - 15.7 M / 2.33 GB
   * - **Fusion, run B** (selected)
     - **0.363**
     - 0.679
     - **0.266**
     - 0.321
     - 0.184
     - **0.312**
     - 0.498
     - **0.43 m**
     - 0.82 m/s
     - 15.7 M / 2.33 GB

**Complementarity.** The camera wins classification (mAP, VRU recall); the radar wins localisation and
velocity. Fusion roughly doubles mAP over the better single sensor and beats both on every metric except
car velocity, where radar alone remains best (0.58 vs 0.82 m/s): the fused velocity head is not yet using
the radar Doppler as directly as the radar-only model does.

3. Ablation: augmentation and class balancing
---------------------------------------------

Run B adds horizontal flip augmentation (p = 0.5, geometry-exact mirror including the camera extrinsics)
and repeat-factor sampling (rare-class keyframes repeated, +1,686 samples per epoch).

* mAP +0.006, VRU recall +0.003, truck/bus +0.029; all other classes within +/-0.005.
* Differences of this size are within typical seed-to-seed variation for a single run; only truck/bus is
  a candidate effect. **No significant gain**; run B kept as the default (no inference cost, +7 %
  training time).
* **Balancing did not help cyclists** (0.183 to 0.184). The per-threshold APs show why: cyclist AP@0.5 m
  0.077 vs AP@4 m 0.264, pedestrian 0.183 vs 0.457. The model mostly **finds** vulnerable road users but
  **places them up to a few metres off**. The bottleneck is localisation (camera depth for small, thin
  objects, 0.4 m BEV cells), not sample frequency.

4. Latency
----------

Measured in the demo renderer, one keyframe at a time, after warm-up: **median 10 ms, p99 12 ms** for GPU
forward pass + box decode (PyTorch bf16, batch 1, RTX 4060 Laptop, 40 keyframes of scene-0103).
JPEG decode and pre-processing on the CPU are excluded; the sensor-to-object-list latency
(:need:`REQ_SYS_001`) is measured end-to-end in the ROS 2 graph in Week 9. The 30 ms budget of the
fusion node is met before any TensorRT optimisation.

5. Demo drives and observations
-------------------------------

``tools/demo/render_drive.py`` renders a validation drive: camera with predicted and ground-truth 3D
boxes, bird's-eye view with radar points, velocity arrows (position in 1 s) and speeds, ego speed from CAN
and measured latency.

.. figure:: ../../assets/demo_scene-0103.gif
   :width: 100%

   scene-0103 (Boston, validation): pedestrians on both sidewalks, waiting for a turning car.

.. list-table::
   :header-rows: 1

   * - Drive
     - Condition
     - Observation
   * - scene-0103
     - day, dense pedestrians
     - Sidewalk pedestrians and cars ahead detected; misses inside crowded groups (recall ~0.3)
   * - scene-0794
     - intersection, Singapore
     - Near vehicles and truck detected; cross traffic at 40-50 m mostly missed (long range is weak)
   * - scene-0915
     - **rain, water on the lens**
     - A water smear blurs the image centre; parked cars missed and one false positive on a building
       wall. A real-data example of a SOTIF triggering condition (lens contamination) for the Week 6
       corruption library and camera-blockage monitoring (:need:`REQ_SYS_002`)

6. Limitations and open items
-----------------------------

* One training run per configuration: no seed-to-seed variance yet.
* Forward-zone metric, not the narrower driving corridor of :need:`REQ_SYS_010`.
* Fused velocity is worse than radar-only: candidate fix is a Doppler-aware velocity branch.
* Vulnerable road users are found but poorly localised: candidates are finer BEV cells near the vehicle
  and stronger radar position cues.
* Not yet isolated: the contribution of the radar depth prior (fusion without it).
* nuScenes radar is a 2D ARS408 (no elevation); results on 4D radar (View-of-Delft) pending access.
