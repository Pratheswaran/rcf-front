SOTIF triggering conditions and corruption library
==================================================

:Purpose: list the conditions that can degrade perception without any component failing (ISO 21448 SOTIF
          "triggering conditions"), and give each one a reproducible software model for testing
:Code: ``perception/rcf/corruptions`` (one library for training, replay and CARLA), unit tests in
       ``perception/tests/test_corruptions.py``
:Used by: robustness matrix ``tools/eval/robustness_matrix.py`` (:need:`REQ_SYS_012`), and later the
          safety monitor (:need:`REQ_SYS_002`) and fault injection in the ROS 2 graph

Catalogue
---------

Severity levels 1-5 are parameter values of the software model. Level 3 is the reference level of
:need:`REQ_SYS_012` (retain at least 80 % of nominal mAP).

.. list-table::
   :header-rows: 1
   :widths: 10 8 32 18 32

   * - ID
     - Sensor
     - Real-world cause
     - Model
     - Severity 1-5
   * - TC-CAM-01
     - camera
     - water drops / smear on the lens (rain)
     - ``cam_water``
     - 0.04, 0.08, 0.15, 0.25, 0.4 (image fraction)
   * - TC-CAM-02
     - camera
     - opaque lens blockage (mud, snow, leaf, sticker)
     - ``cam_blockage``
     - 0.05, 0.1, 0.2, 0.35, 0.5 (image fraction)
   * - TC-CAM-03
     - camera
     - defocus / fogged lens
     - ``cam_blur``
     - 1.0, 2.0, 3.5, 5.0, 8.0 (blur sigma px @800)
   * - TC-CAM-04
     - camera
     - low sun / oncoming headlights
     - ``cam_glare``
     - 0.15, 0.3, 0.45, 0.6, 0.8 (glare strength)
   * - TC-CAM-05
     - camera
     - underexposure with sensor noise (dusk, tunnel)
     - ``cam_low_light``
     - 0.5, 0.3, 0.15, 0.08, 0.04 (exposure gain)
   * - TC-CAM-06
     - camera
     - camera frame lost (link loss, overload)
     - ``cam_frame_loss``
     - binary (on/off)
   * - TC-CAM-07
     - camera
     - camera pitch differs from calibration (mount drift)
     - ``cam_extrinsic``
     - 0.25, 0.5, 1.0, 1.5, 2.0 (deg)
   * - TC-CAM-08
     - camera
     - camera yaw differs from calibration (mount drift)
     - ``cam_extrinsic_yaw``
     - 0.25, 0.5, 1.0, 1.5, 2.0 (deg)
   * - TC-RAD-01
     - radar
     - detections lost (radome dirt, snow, heavy rain)
     - ``rad_dropout``
     - 0.2, 0.4, 0.6, 0.8, 0.95 (fraction lost)
   * - TC-RAD-02
     - radar
     - no radar data (sensor or network fault)
     - ``rad_loss``
     - binary (on/off)
   * - TC-RAD-03
     - radar
     - false detections (rain, spray, interference)
     - ``rad_clutter``
     - 20, 50, 100, 200, 400 (added points)
   * - TC-RAD-04
     - radar
     - multipath ghost targets (walls, guardrails, plates)
     - ``rad_ghost``
     - 1, 2, 4, 6, 10 (ghost clusters)
   * - TC-RAD-05
     - radar
     - Doppler compensation error (ego-speed bias)
     - ``rad_doppler_bias``
     - 0.25, 0.5, 1.0, 2.0, 4.0 (m/s)
   * - TC-RAD-06
     - radar
     - radar yaw misalignment (impact, repair)
     - ``rad_misalign``
     - 0.5, 1.0, 2.0, 3.0, 5.0 (deg)

Evidence from real data
-----------------------

* **TC-CAM-01** (water on the lens) occurs in the nuScenes validation drive ``scene-0915`` (rain, Boston): a
  water smear blurs the image centre, parked cars are missed and a false positive appears on a building
  wall (see the Week 5 verification report). The software model reproduces the visual effect
  (blurred, low-contrast patches); its parameters are not fitted to that drive.
* Radar effects are modelled on the accumulated, ego-motion compensated point cloud (5 scans). Clutter and
  ghosts get weak radar cross-sections and plausible velocities so that simple RCS thresholds cannot
  remove them.

Modelling notes and limitations
-------------------------------

* The models are **approximations** chosen to be reproducible and severity-ordered; none is physically
  calibrated. They test sensitivity, not real-world performance under that weather.
* **TC-CAM-07/08** do not change the image: they give the model a calibration that is off by the given pitch
  or yaw, which is equivalent to the camera having moved after calibration. Pitch barely affects a
  bird's-eye-view detector (first robustness run: 0.98 retention at 2 deg); yaw shifts objects sideways and
  was added after that run.
* **TC-RAD-05** adds a velocity error along each detection's line of sight, which is what a wrong ego speed
  does to Doppler compensation. **TC-RAD-06** rotates detections and velocities about the approximate radar
  mount (x = 3.4 m).
* Not yet modelled: radar-camera time offset and frame-to-frame effects (they need sequences and ego speed;
  planned for replay in the ROS 2 graph), snow cover, and interference patterns of specific radars.
* nuScenes uses a 2D radar (no elevation), so elevation-dependent effects cannot be tested here.
