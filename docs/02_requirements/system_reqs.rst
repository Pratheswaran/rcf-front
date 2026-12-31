System Requirements
===================

Conventions
-----------
- Every requirement uses **"shall"**, has a unique ID and states a measurable
  acceptance criterion.
- **Verification** names the method: test, analysis, review or inspection.
- **ASIL** and the safety goal a requirement satisfies come from the hazard analysis and risk assessment
  (:doc:`../01_safety/hara`); safety mechanisms of SG_01 carry ASIL C after decomposition, detection
  performance carries ASIL A from SG_02, the compute budget is QM.
- "Reference platform" means the RTX 4060 Laptop GPU under the budgets in ADR-0004.

Timing and resources
--------------------

.. req:: End-to-end perception latency
   :id: REQ_SYS_001
   :asil: A
   :satisfies: SG_02
   :status: draft
   :verification: test
   :rationale: AEB/ACC functions need fresh object data every control cycle.

   The system shall publish the fused object list within 100 ms (p99) of the
   sensor timestamp, at a rate of at least 10 Hz.

.. req:: Compute resource budget
   :id: REQ_SYS_014
   :asil: QM
   :status: draft
   :verification: test
   :rationale: Automotive SoCs share memory and CPU with other functions.

   On the reference platform, the deployed perception stack shall use at most
   1.5 GB of GPU memory and at most 4 CPU cores, with batch size 1.

.. req:: Quantization accuracy loss
   :id: REQ_SYS_003
   :asil: A
   :satisfies: SG_02
   :status: draft
   :verification: test
   :rationale: INT8 inference is needed for embedded latency budgets but must not erode safety-relevant accuracy.

   The deployed INT8 or mixed-precision model shall lose at most 1.0 mAP point
   compared with the FP32 reference model on the same evaluation set.

Ego-motion and radar pre-processing
-----------------------------------

.. req:: Ego speed estimation accuracy
   :id: REQ_SYS_004
   :asil: A
   :satisfies: SG_02
   :status: draft
   :verification: test
   :rationale: Doppler compensation and tracking depend directly on ego velocity.

   Within the ODD, the estimated ego speed shall have an RMSE of at most
   0.1 m/s against the dataset reference pose.

.. req:: Radar Doppler ego-motion compensation
   :id: REQ_SYS_005
   :asil: A
   :satisfies: SG_02
   :status: draft
   :verification: test
   :rationale: Uncompensated Doppler makes static objects look like moving ones.

   The system shall compensate each radar detection's radial velocity for ego
   motion, including the lever-arm effect of the radar mounting position, such that
   the residual radial velocity of stationary detections has an RMS of at most 0.1 m/s
   while the vehicle is moving (verification method changed in ADR-0010).

.. req:: Radar-camera time alignment
   :id: REQ_SYS_006
   :asil: A
   :satisfies: SG_02
   :status: draft
   :verification: test
   :rationale: Radar and camera are not hardware-synchronized; unaligned data shifts objects at speed.

   The system shall propagate radar detections to the camera timestamp using
   the estimated ego motion before fusion.

.. req:: Online radar yaw-misalignment estimation
   :id: REQ_SYS_007
   :asil: A
   :satisfies: SG_02
   :status: draft
   :verification: test
   :rationale: Radar mounting drifts over a vehicle's life; misalignment shifts every detection laterally.

   For yaw misalignments up to ±3°, the system shall estimate the radar yaw
   misalignment with an error of at most 0.3° within 30 s of driving in the ODD.

.. req:: Ego-motion consistency monitoring
   :id: REQ_SYS_008
   :asil: C
   :satisfies: SG_01
   :status: draft
   :verification: test
   :rationale: Disagreement between CAN and radar ego-motion reveals wheel slip, sensor faults or misalignment.

   The system shall report an ego-motion inconsistency to the health monitor
   when CAN-based and radar-based ego speed differ by more than 0.5 m/s for
   longer than 1 s.

Object detection
----------------

.. req:: Detected object classes and zone
   :id: REQ_SYS_009
   :asil: A
   :satisfies: SG_02
   :status: draft
   :verification: test
   :rationale: These classes cover the FCW/AEB-relevant road users in the ODD.

   The system shall detect cars, trucks/buses, pedestrians and cyclists within
   the forward perception zone of 0-50 m range and about ±32° azimuth.

.. req:: Vulnerable road user recall
   :id: REQ_SYS_010
   :asil: A
   :satisfies: SG_02
   :status: draft
   :verification: test
   :rationale: Missed pedestrians and cyclists are the most severe perception failure for AEB.

   At a false-positive rate of at most 0.1 per frame, pedestrian and cyclist
   recall in the driving corridor shall exceed both the camera-only and the
   radar-only baseline models.

.. req:: Calibrated position uncertainty
   :id: REQ_SYS_011
   :asil: A
   :satisfies: SG_02
   :status: draft
   :verification: test
   :rationale: Downstream tracking and the safety monitor rely on honest uncertainty estimates.

   Each detection shall carry a position uncertainty whose 90 % prediction
   interval achieves at least 88 % empirical coverage in every class and range bin.

.. req:: Robustness to single-sensor degradation
   :id: REQ_SYS_012
   :asil: A
   :satisfies: SG_02
   :status: draft
   :verification: test
   :rationale: SOTIF triggering conditions such as lens blockage or radar dropout must not collapse performance.

   For each partial single-sensor degradation (every triggering condition in the catalogue except total
   loss of a sensor) at severity level 3, the system shall retain at least 80 % of its nominal mAP.
   Total loss of a sensor is covered by :need:`REQ_SYS_017` (ADR-0011).

Tracking and output
-------------------

.. req:: Object list content
   :id: REQ_SYS_013
   :asil: A
   :satisfies: SG_02
   :status: draft
   :verification: inspection
   :rationale: Consumers such as AEB and ACC need state, uncertainty and urgency for each object.

   Each object in the output list shall include a track ID, class, position,
   velocity, covariance, existence probability and time-to-collision.

Health monitoring and degraded modes
------------------------------------

.. req:: Sensor degradation detection
   :id: REQ_SYS_002
   :asil: C
   :satisfies: SG_01
   :status: draft
   :verification: test
   :rationale: SOTIF requires detecting triggering conditions that degrade perception.

   The system shall detect camera blockage and radar dropout and report a
   degraded health state within 300 ms of onset.

.. req:: Degraded-mode behaviour
   :id: REQ_SYS_015
   :asil: C
   :satisfies: SG_01
   :status: draft
   :verification: test
   :rationale: A function running on degraded perception must reduce its authority rather than act on untrusted data.

   While in a degraded state, the system shall publish the active degraded mode,
   and the demonstration AEB consumer shall restrict itself to warnings only.

.. req:: Out-of-ODD and missing-input handling
   :id: REQ_SYS_016
   :asil: C
   :satisfies: SG_01
   :status: draft
   :verification: test
   :rationale: Outside the ODD the system has no validated performance and must say so.

   The system shall report the function as unavailable when ego speed exceeds
   70 km/h, when the ego-motion input is missing for more than 200 ms, or when both the camera and the
   radar input are missing for more than 250 ms (ADR-0013). Loss of only one of them is handled by
   :need:`REQ_SYS_017`.

.. req:: Single-sensor fallback on total sensor loss
   :id: REQ_SYS_017
   :asil: A
   :satisfies: SG_02
   :status: draft
   :verification: test
   :rationale: Fusion must never make the system worse than the sensor that still works (ADR-0011).

   When the camera or the radar input is lost (no frame, black or frozen frame, or no detections) for
   more than 250 ms (about three nominal frame periods, ADR-0013), the system shall switch to a perception path using only the remaining sensor,
   whose mAP shall be no lower than that of the corresponding single-sensor baseline, and shall enter a
   degraded mode according to :need:`REQ_SYS_015`.

.. req:: Collision avoidance with a stopped lead vehicle (demonstration AEB)
   :id: REQ_SYS_018
   :asil: A
   :satisfies: SG_02
   :status: draft
   :verification: test
   :rationale: FMVSS 127 requires AEB to avoid a stopped lead vehicle up to 80 km/h without driver braking; the
               project KPI table set 0 collisions in nominal closed-loop scenarios (ADR-0021).

   With correct object input (object-level SIL, ADR-0019), the demonstration AEB consumer shall bring the ego
   vehicle to a stop at least 1.0 m short of a stopped lead vehicle in its lane for test speeds from 20 to
   70 km/h (the ODD, :need:`REQ_SYS_016`), under the nominal and the degraded brake assumptions of ADR-0020.

.. req:: No false activation on objects beside the ego path (demonstration AEB)
   :id: REQ_SYS_019
   :asil: C
   :satisfies: SG_01
   :status: draft
   :verification: test
   :rationale: FMVSS 127 S5.3 forbids automatic braking of 0.25 g or more in its false-activation tests; nuisance
               braking can cause rear-end collisions and loss of driver trust (ADR-0022).

   With correct object input (object-level SIL, ADR-0019), the demonstration AEB consumer shall not request a
   deceleration of 0.25 g or more when the ego vehicle drives at 70 or 80 km/h between two stationary vehicles
   4.5 m apart (pass-through) or past a slower vehicle in the adjacent lane. A warning is allowed.
