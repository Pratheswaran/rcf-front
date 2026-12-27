Model card: RCF-Front fusion v0.2 (run D)
=========================================

:Model: camera + radar bird's-eye-view detector, frozen for deployment as ``rcf_fusion_v0.2``
:Weights: ``checkpoints/frozen/rcf_fusion_v0.2.pt``; SHA-256, training command and code commit in
          ``docs/06_model/frozen_model_v0.2.json`` (weights are not published: dataset licence)
:Companion configuration: ``perception/rcf/uncertainty/conformal_runD.json`` (uncertainty),
                          ``perception/rcf/monitor/thresholds.json`` (health monitor)
:Status: research prototype, **not** a production or safety-certified function

Intended use
------------

* Front-sector object detection (car, truck/bus, pedestrian, cyclist) for an ADAS demonstrator:
  0-50 m, +/-32 deg, below 70 km/h (ODD), inside the RCF-Front stack with the health monitor and
  single-sensor fallback (ADR-0011).
* Inputs: one front camera image (resized to 448 x 800) with calibration, and 5 accumulated, ego-motion
  and Doppler compensated scans of a 2D automotive radar (nuScenes ARS408 layout).
* Outputs per detection: class, 3D box, yaw, velocity, raw score; with the companion configuration also a
  calibrated probability and 90 % position / velocity radii.

**Out of scope:** use outside the ODD, other sensor setups without re-calibration and re-validation,
any vehicle-control decision without the monitor and fallback, commercial use (dataset licence).

Architecture
------------

ResNet-18 image encoder (ImageNet initialisation), Lift-Splat-Shoot view transform with 50 depth bins
(1-51 m) and a radar depth prior; pillar-style radar encoder; per-cell reliability gate; concatenation into
a 128 x 128 BEV grid (0.4 m); ResNet-style BEV backbone; CenterPoint-style head. 15.76 M trainable
parameters (the manifest counts 15.90 M floating-point values, including fixed buffers such as the camera
frustum).

Training
--------

* **Data:** nuScenes v1.0-trainval, official train split: 28,130 front-camera keyframes from Boston and
  Singapore (2018), day and night, some rain. Lidar used only to supervise depth during training.
* **Recipe:** run B (10 epochs: flip augmentation, repeat-factor class balancing, AdamW, OneCycle, bf16),
  then run D: 5 epochs fine-tuning (lr 2e-4) with modality dropout (camera 10 %, radar 10 %) and random
  corruptions from the SOTIF catalogue (30 %, severity 1-5). RTX 4060 Laptop 8 GB, peak 2.5 GB,
  about 2 h 45 min in total.

Performance (nuScenes validation, 6,019 keyframes, front zone)
--------------------------------------------------------------

Centre-distance AP (nuScenes convention, front zone only: not comparable to the nuScenes leaderboard).

.. list-table::
   :header-rows: 1

   * - Class
     - AP (mean of 0.5/1/2/4 m)
     - AP @ 0.5 m
     - Position error (ATE)
     - Velocity error (AVE)
   * - Car
     - 0.679
     - 0.497
     - 0.42 m
     - 0.78 m/s
   * - Truck/bus
     - 0.301
     - 0.050
     - 0.74 m
     - 0.92 m/s
   * - Pedestrian
     - 0.307
     - 0.174
     - 0.65 m
     - 0.75 m/s
   * - Cyclist
     - 0.211
     - 0.101
     - 0.53 m
     - 0.66 m/s

mAP **0.375**; vulnerable-road-user recall at 0.1 false positives per frame **0.306**.
Baselines on the same data: radar-only 0.121, camera-only 0.189.

**Latency:** about 10 ms median per frame (GPU forward + decode, PyTorch bf16, batch 1, measured on the
run B architecture; the gate adds 0.08 M parameters). TensorRT measurement in Week 9.

Robustness (602 validation frames, severity 3)
----------------------------------------------

* Retains at least 80 % of clean mAP under: water on the lens, glare, camera pitch and yaw error, radar
  dropout, clutter, ghosts and Doppler bias (8 of 12 partial conditions).
* Below 80 %: lens blockage (0.78), blur (0.59), low light (0.59), radar misalignment (0.797).
* Total sensor loss: 0.102 without camera and 0.164 without radar; with the monitor and fallback the
  system reaches 0.112 and 0.176, never below the surviving sensor (:need:`REQ_SYS_017`).

Calibrated uncertainty (split by recording, checked on held-out recordings)
---------------------------------------------------------------------------

.. list-table::
   :header-rows: 1

   * - Class
     - 90 % position radius, 0-15 / 15-30 / 30-50 m
     - 90 % velocity radius
   * - Car
     - 0.44 / 1.07 / 2.78 m
     - 1.8-2.6 m/s
   * - Truck/bus
     - 1.28 / 2.90 / 2.85 m
     - 3.5-6.0 m/s
   * - Pedestrian
     - 2.26 / 2.95 / 3.33 m
     - about 1.6 m/s
   * - Cyclist
     - 1.29 / 3.17 / 2.99 m
     - 1.7-2.5 m/s

Mean coverage on held-out recordings 89.8 % (target 90 %); calibrated scores reduce the expected
calibration error from 0.06-0.09 to 0.01-0.04. Radii hold for detections that match a real object.

Known limitations
-----------------

1. **Vulnerable road users are found but poorly localised** (90 % radius 2-3 m even up close) and their
   speed is barely resolved (+/-1.6 m/s): a tracker is needed before pedestrian speed is used.
2. **Long range:** cross traffic at 40-50 m is often missed.
3. **Weather:** trained on two cities in 2018 with only two rainy days in the dataset; real lens water
   (validation scene-0915) causes misses and false positives. Camera wetness cannot be estimated
   reliably from this data (feasibility report).
4. **Undetected degradation:** lens water and blockage are not flagged by the single-frame monitor
   (AUROC 0.51 / 0.58); temporal checks are planned.
5. **Coverage gap:** 90 % intervals hold on average but not for rare cells (truck/bus at 0-15 m: 71 %).
6. **Sensor:** 2D radar without elevation; 4D radar (View-of-Delft) not yet evaluated.
7. **Evidence:** one training seed per configuration; differences below about 0.01 mAP are not
   meaningful. Run D trained for 15 epochs in total, against 10 for the baselines.
8. **Reliability gate inactive:** robustness comes from the training recipe; the gate does not
   down-weight failed sensors and is not used as a health signal.

Licence and data
----------------

Code: Apache-2.0. Training data: nuScenes (CC BY-NC-SA 4.0, non-commercial); the weights are derived
from it and are not distributed.
