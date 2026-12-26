Verification report: ego-motion and radar pre-processing (v0.1)
===============================================================

:Release: v0.1 (Week 3)
:Data: nuScenes ``v1.0-mini`` + CAN bus expansion: 10 scenes, 2 vehicles (n008 Boston, n015 Singapore)
:Reproduce: ``tools/ego/*.py`` in the dev container, in this order: ``can_speed_study``, ``ekf_study``,
            ``radar_ego_study``, ``radar_comp_diagnostic``, ``misalignment_study``, ``consistency_study``
:Scope warning: nuScenes-mini is small (2 validation scenes for calibrated KPIs). All results must be
                confirmed on the full validation split before being treated as final.

Summary
-------

.. list-table::
   :header-rows: 1

   * - Requirement
     - Test
     - Target
     - Result (mini)
     - Verdict
   * - :need:`REQ_SYS_004` ego speed
     - :need:`TEST_SYS_004`
     - RMSE <= 0.1 m/s
     - 0.081 m/s (scene-0916: 0.102)
     - PASS (borderline scene)
   * - :need:`REQ_SYS_005` Doppler compensation
     - :need:`TEST_SYS_005`
     - stationary residual <= 0.1 m/s
     - 0.087 m/s (dataset's own: 0.183)
     - PASS (method changed, ADR-0010)
   * - :need:`REQ_SYS_007` radar yaw misalignment
     - :need:`TEST_SYS_007`
     - <= 0.3 deg within 30 s, offsets up to +/-3 deg
     - converged in 0.1 to 8.3 s, all offsets
     - PASS (relative to baseline)
   * - :need:`REQ_SYS_008` CAN-vs-radar consistency
     - :need:`TEST_SYS_008`
     - flag > 0.5 m/s for > 1 s
     - 50/50 correct drill outcomes, 0 false alarms
     - PASS (thin nominal margin)

1. Wheel odometry and calibration
---------------------------------
The wheel radius is not documented, so the effective radius and the wheel-message delay were fitted
jointly on the 8 training scenes and evaluated on the 2 validation scenes. Rear wheels are used
(front-wheel-drive car: no traction slip at the rear).

* Effective radius **0.302 m**, 2.6% below the tyre specification (0.310 m), as expected for a loaded tyre.
* With the specification radius the error grows with speed (up to 0.354 m/s at 12 m/s mean speed);
  after calibration it is flat at 0.03 to 0.07 m/s, the signature of a removed scale error.
* Validation RMSE **0.081 m/s** (scene-0103: 0.052, scene-0916: 0.102).

.. image:: figures/can_speed_v1.0-mini.png
   :width: 100%

2. Speed / yaw-rate EKF (bicycle model)
---------------------------------------
State: speed, yaw rate, acceleration, gyro bias. Measurements: rear wheels, IMU gyro, kinematic bicycle
constraint from the steering angle. Calibrated on training scenes: IMU gain +1.001, steering ratio 15.01,
steering offset +0.90 deg.

.. list-table:: Yaw-rate RMSE vs localisation reference [deg/s]
   :header-rows: 1

   * - Estimator
     - train
     - val
   * - IMU only
     - 0.06
     - 0.07
   * - Bicycle model only (steering + wheels)
     - 0.46
     - 0.60
   * - EKF full
     - 0.31
     - 0.48
   * - EKF without IMU (sensor-loss fallback)
     - 0.45
     - 0.59
   * - EKF without steering
     - 0.05
     - 0.04

* The reference yaw rate is very likely derived from the same IMU, so it cannot judge the IMU fairly;
  the IMU-based rows look optimistic for that reason.
* **IMU-loss fallback:** wheels + steering keep yaw rate within about 0.6 deg/s (degraded-mode evidence
  for :need:`REQ_SYS_015`).
* Speed: the EKF equals the wheels (0.047 / 0.081 m/s); with a single speed sensor a filter cannot remove a
  systematic error.
* Defect found and fixed: the filter could start at 0 m/s when an IMU message arrived first; the outlier
  gate then rejected correct wheel readings for about 1.3 s. A regression test now covers it.
* The learned gyro bias changes sign between scenes: the bias state absorbs bicycle-model error in hard
  turns. Tuning is deferred until an independent yaw reference is available.

.. image:: figures/ekf_v1.0-mini.png
   :width: 100%

3. Radar Doppler ego-velocity and lever arm
-------------------------------------------
Per scan, the sensor velocity is fitted to stationary returns with RANSAC (100% valid fits while moving),
then the lever-arm term (yaw rate x mounting position, radar about 3.41 m ahead of the rear axle) is removed.

* Lateral velocity at the rear axle while turning: **1.074 m/s without correction, 0.178 m/s with it**
  (the measured sensor lateral velocity follows yaw rate x 3.41 m closely).
* Speed RMSE vs reference: radar 0.183 m/s (straight 0.155, turning 0.329); wheels 0.059 m/s
  (straight 0.041, turning 0.124). The radar is a cross-check, not a replacement for the wheels.

.. image:: figures/radar_ego_v1.0-mini.png
   :width: 100%

4. Doppler compensation and timing diagnostic
---------------------------------------------
Our compensation disagreed with the dataset's compensated velocities by 0.138 m/s (initial FAIL).
Reverse-engineering the velocity the dataset used showed:

* It includes the lever arm (lateral slope 0.99) and uses the right scale (1.002): the first hypothesis
  (dataset ignores the lever arm) was **rejected**.
* Stationary-target residual after compensation: **ours 0.087 m/s, dataset 0.183 m/s**.
* Time lags: wheels 30 ms behind radar, localisation reference 70 ms behind wheels and 110 ms behind radar
  (self-consistent). Speed KPIs against the reference are therefore pessimistic during acceleration.
* Decision: verify :need:`REQ_SYS_005` by the stationary residual (ADR-0010).

.. image:: figures/radar_comp_diag_v1.0-mini.png
   :width: 100%

5. Radar yaw-misalignment estimation
------------------------------------
Each scan compares the Doppler sensor-velocity direction with the direction predicted from wheels, IMU and
lever arm; scans are combined with a speed-weighted median (speed > 3 m/s, yaw rate < 10 deg/s).
Offsets of 0, +/-0.5, +/-1, +/-2 and +/-3 deg were injected in software.

* Every injected offset was recovered relative to the 0-deg baseline; convergence within 0.3 deg took
  0.1 to 8.3 s (limit: 30 s).
* **Limitation:** a software rotation shifts every scan by exactly the injected angle, so this test proves
  tracking of changes and convergence speed, not absolute accuracy.
* **Baselines (absolute):** vehicle n008 (Boston) +0.57 to +0.64 deg; vehicle n015 (Singapore) -0.35 to
  -0.56 deg, stable from July to November 2018. Mounting calibration and road-camber crabbing are confounded
  (one vehicle per city, right- vs left-hand traffic).

.. image:: figures/misalignment_v1.0-mini.png
   :width: 100%

6. CAN-vs-radar consistency monitor
-----------------------------------
Rule: flag when wheel and radar speeds differ by more than 0.5 m/s for longer than 1 s; clear after 1 s of
agreement (hysteresis); radar gaps restart the timer. Five drills per scene were injected into the wheel
signal: nominal, tyre +8%, 2 s slip, 0.6 s slip, frozen wheels.

* 50/50 correct outcomes: no false alarms; short slip ignored; 2 s slip flagged 1.03 to 1.13 s after onset;
  tyre and frozen-wheel faults flagged exactly where the error really exceeded the threshold.
* **Thin margin:** nominal disagreement is median 0.08, p95 0.24, p99 0.49, max 1.05 m/s. Zero false
  alarms rely on the 1 s persistence. The radar reads about 1% above the wheels at 12 to 15 m/s, which
  grows toward the 70 km/h ODD limit.

.. image:: figures/consistency_v1.0-mini.png
   :width: 100%

Open items
----------
* Confirm all KPIs on the full nuScenes validation split (stream-and-prune pipeline is ready).
* Radar speed about 1% above wheels/reference at 12 to 15 m/s: investigate mount pitch, Doppler scale,
  reference scale; consider online radar/wheel scale estimation for the consistency monitor.
* Independent yaw-rate reference for EKF tuning (gyro-bias state).
* Position-error metric for multi-scan radar accumulation at speed.
