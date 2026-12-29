Verification report: C++ port and ROS 2 nodes (Week 8)
======================================================

:Question: does the production-style C++ reproduce the validated Python prototypes, and does it behave
           correctly as ROS 2 nodes on a real-time replay of recorded data?
:Code: ``ros2_ws/src/rcf_ego_motion`` (radar Doppler ego-velocity, speed/yaw EKF, reorder buffer,
       ``ego_motion_node``), ``ros2_ws/src/rcf_radar_preproc`` (accumulation, dead-reckoning odometry,
       ``radar_preproc_node``), ``tools/golden``, ``tools/replay``
:Build: C++17, Eigen 3.4, core libraries without ROS dependency, ``-Wall -Wextra -Wpedantic -Wconversion
        -Werror``; ``make ros-test`` locally, GitHub Actions workflow ``cpp`` on every change
:Decision: ADR-0007 (Python prototype, C++ port verified by golden-output equivalence)

Summary
-------

.. list-table::
   :header-rows: 1

   * - Check
     - Data
     - Result
   * - Radar Doppler ego-velocity, C++ vs Python
     - 122 nuScenes radar scans + 42 synthetic
     - identical inlier masks; velocities within 1e-4 m/s
   * - Speed/yaw EKF, C++ vs Python
     - 18,881 steps of nuScenes CAN data (all sensors, IMU lost) + 3,665 synthetic
     - max difference 7e-11 (real), 2.8e-10 (synthetic, incl. spike rejection and missing values)
   * - Multi-scan accumulation, C++ vs Python
     - synthetic + nuScenes keyframes, 3 modes
     - max difference 1e-8 m
   * - ``ego_motion_node`` on a real-time replay
     - scene-0061, 5,600 measurements
     - **bit-identical to Python at 5,599 of 5,599 stamps**; 33 us per measurement; speed RMSE 0.067 m/s
   * - ``radar_preproc_node`` on a real-time replay
     - scene-0061, 247 scans, 80,482 points
     - newest scan exact; 0.5 s-old points median 5 cm / p95 16 cm (without compensation p95 4.8 m)
   * - Continuous integration
     - clean ``ros:humble-ros-base`` machine
     - 31 C++ tests pass (first run 59 s)

1. Method: golden-output equivalence
------------------------------------

The Python reference writes **golden files**: exact inputs and the outputs it computed. The C++ unit tests
feed the same inputs and must reproduce the outputs (tolerance 1e-4).

* **Randomness made testable:** RANSAC draws random point pairs, and Python and C++ random generators
  differ. The Python reference records the pairs it tried; the C++ test replays them. Production code still
  draws its own pairs.
* **Licence:** golden files derived from nuScenes contain dataset content and are never committed
  (git-ignored, generated locally). Committed synthetic golden files keep CI meaningful without the dataset.
* **Fail loudly:** a golden file containing ``nan`` (radar scans earlier than the first CAN message) made the
  first C++ reader stop silently after one scan. The generator now refuses non-finite values and the reader
  reports a parse error naming the scan.

2. Equivalence results
----------------------

.. list-table::
   :header-rows: 1

   * - Sequence (EKF)
     - Steps
     - Max abs difference C++ vs Python
   * - scene-0061, all sensors
     - 5,599
     - 6.7e-11
   * - scene-0061, IMU lost
     - 3,701
     - 6.6e-11
   * - scene-0103, all sensors
     - 5,757
     - 6.3e-11
   * - scene-0103, IMU lost
     - 3,824
     - 6.2e-11
   * - 4 synthetic sequences (spike, missing values, wheels only)
     - 3,665
     - <= 2.8e-10

The remaining differences come from rounding the golden files to 12 digits. Further unit tests: the filter
waits for the first wheel speed (Week 3 start-up bug), rejects a 5 m/s wheel-speed spike, and keeps its
covariance symmetric and positive over 1,000 cycles (Joseph-form update).

3. ego_motion node on replay
----------------------------

Wheel speeds, IMU yaw rate and steering angle from the recording (``tools/replay/replay_mcap.py``, original
timing, recorded bytes) feed ``ego_motion_node``; ``check_ego_motion.py`` compares ``/ego/twist`` with the
Python EKF run offline on the same recording.

.. list-table::
   :header-rows: 1

   * - Metric
     - Result
   * - Measurements in / outputs
     - 5,600 / 5,599 (Python 5,599)
   * - Max difference node vs Python
     - 0 (bit-identical, 100 % of stamps)
   * - Out-of-order arrivals (reordered / dropped)
     - 262 (max 0.4 ms late) / 0
   * - Processing time per measurement
     - 33 us mean, 276 us max (budget 2 ms)
   * - Speed RMSE vs CAN pose reference
     - 0.067 m/s (Python: 0.067 m/s)

4. radar_preproc node on replay
-------------------------------

``radar_preproc_node`` moves older radar scans with poses it dead-reckons from ``/ego/twist``, the only motion
information a vehicle has. The reference is the Python accumulation with the dataset's map poses and the
exact sensor mounting. Error = ground-plane distance between node and reference point positions.

.. list-table::
   :header-rows: 1

   * - Scan age
     - Points
     - Node median / p95
     - Without compensation p95
   * - 0-0.05 s
     - 16,222
     - 0.000 / 0.000 m
     - 0.000 m
   * - 0.05-0.15 s
     - 19,301
     - 0.020 / 0.080 m
     - 1.42 m
   * - 0.15-0.25 s
     - 27,695
     - 0.034 / 0.125 m
     - 3.12 m
   * - 0.25-0.50 s
     - 17,264
     - 0.050 / 0.161 m
     - 4.83 m

All 80,482 points: median 0.025 m, p95 0.116 m, max 0.45 m, against p95 3.27 m without compensation
(28x better). 247 of 247 clouds produced, none extrapolated; about 130 us per cloud.

**Calibration finding:** the first run showed a constant 0.17 m error at every scan age, including the
newest scan where no motion is compensated. Cause: the node used a hard-coded mounting with yaw 0; the real
mounting has **0.20 deg** yaw (0.14 m sideways at 40 m). The node now reads the mounting from the transform
tree (``/tf``, ``/tf_static``); the newest-scan error dropped to 0.

5. Integration lessons
----------------------

.. list-table::
   :header-rows: 1

   * - Symptom
     - Cause
     - Fix
   * - EKF node only 18 % identical to Python (max 0.015 m/s)
     - Three subscriptions; the executor delivers waiting messages in its own order, not by stamp
     - 20 ms reorder buffer (C++ class with tests) -> bit-identical
   * - Twice as many outputs as inputs, RMSE 1.06 m/s
     - A node left running in another container joined the same topics (DDS discovery across containers)
     - ``ROS_LOCALHOST_ONLY=1`` per run; checker counts publishers and warns
   * - Node kept running after the replay script finished
     - Background jobs in non-interactive shells ignore SIGINT; ``ros2 run`` also wraps the process
     - start the binary directly, stop with SIGTERM, force-stop as last resort
   * - Constant 0.17 m radar offset
     - Hard-coded sensor calibration
     - mounting from the transform tree
   * - Golden test read 1 of 122 scans
     - ``nan`` in the golden file stopped the C++ reader silently
     - generator rejects non-finite values; reader fails loudly

6. Continuous integration
-------------------------

``.github/workflows/cpp.yml`` builds and tests the workspace in the official ``ros:humble-ros-base`` image on
every change to ``ros2_ws``. Dependencies come from the packages' ``package.xml`` through rosdep, so a missing
declaration fails the build. The first run passed in 59 s.

7. Open items
-------------

* **REQ_SYS_006** (radar propagated to the camera timestamp): the accumulation can target any reference time;
  the node currently targets the newest radar scan. The camera timestamp becomes the reference in the fusion
  node (Weeks 9-10).
* Composable nodes in one container with intra-process communication; launch files with parameters.
* Radar Doppler ego-velocity and the CAN-vs-radar consistency monitor are ported as libraries but not yet
  running in a node.
* End-to-end timing under load (REQ_SYS_001) is measured once the TensorRT fusion node exists (Week 9).
* Only scene-0061 replayed; more scenes (turns, stops, night) to be added to the replay campaign.
