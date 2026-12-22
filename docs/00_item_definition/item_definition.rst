Item Definition
===============

.. note::
   RCF-Front is a portfolio project, not a production item. ISO 26262 and
   ISO 21448 (SOTIF) terminology is used to structure the work the way a
   Tier 1 pre-development project would be structured.

Purpose
-------
RCF-Front provides **front-sector object perception** for driver-assistance
functions such as Forward Collision Warning (FCW), Automatic Emergency
Braking (AEB) and Adaptive Cruise Control (ACC). It fuses one forward camera
with one forward 4D radar and uses vehicle CAN signals for ego-motion.

Item boundary
-------------
**In scope**

- Camera and radar pre-processing (time alignment, Doppler ego-motion compensation)
- Ego-motion estimation from CAN signals (wheel speeds, steering angle, yaw rate)
- Online radar yaw-misalignment estimation
- Camera-radar fusion network and 3D object detection
- Multi-object tracking with an object list output
- Runtime sensor health monitoring and degraded modes
- A demonstration FCW/AEB consumer used only to evaluate end-to-end behaviour

**Out of scope**

- Production braking control, actuator interfaces and HMI
- Sensor hardware design, sensor-internal signal processing and calibration rigs
- Rear and side perception, parking functions
- Localisation, mapping and path planning

Functions
---------
.. list-table::
   :header-rows: 1
   :widths: 10 30 60

   * - ID
     - Function
     - Description
   * - F1
     - Ego-motion estimation
     - Estimate ego velocity and yaw rate from CAN signals and radar Doppler; detect inconsistency between the two.
   * - F2
     - Radar pre-processing
     - Compensate radar Doppler for ego-motion, align radar points to the camera timestamp, accumulate sweeps.
   * - F3
     - Fused object detection
     - Detect cars, trucks, pedestrians and cyclists in a bird's-eye-view grid with position uncertainty.
   * - F4
     - Object tracking
     - Track detected objects over time and output position, velocity, covariance and time-to-collision.
   * - F5
     - Health monitoring
     - Detect camera and radar degradation, select a degraded mode and report health.
   * - F6
     - Demo FCW/AEB consumer
     - Issue warning and braking requests from the object list to evaluate system-level behaviour in simulation.

External interfaces
-------------------
.. list-table::
   :header-rows: 1
   :widths: 25 15 40 20

   * - Interface
     - Direction
     - Content
     - Nominal rate
   * - Front camera
     - Input
     - RGB image, intrinsics and extrinsics
     - 10-12 Hz
   * - Front 4D radar
     - Input
     - Point cloud: range, azimuth, elevation, Doppler, RCS
     - 13-20 Hz
   * - Vehicle CAN
     - Input
     - Wheel speeds, steering angle, yaw rate, longitudinal and lateral acceleration
     - 50-100 Hz
   * - Object list
     - Output
     - Tracked objects with class, pose, velocity, covariance, existence probability, TTC
     - 10 Hz
   * - Sensor health
     - Output
     - Health state per sensor and overall degraded mode
     - 10 Hz

Assumptions
-----------
- Sensor intrinsics and extrinsics are known at start-up; only radar yaw drift is estimated online.
- Sensor timestamps share a common clock; radar is not hardware-triggered with the camera.
- The development compute target is an RTX 4060 Laptop GPU under enforced embedded-style budgets,
  used as a stand-in for an automotive SoC such as NVIDIA Jetson Orin.
