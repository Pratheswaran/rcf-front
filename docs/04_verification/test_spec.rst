Test Specification
==================

.. test:: Replay latency measurement
   :id: TEST_SYS_001
   :status: planned
   :verifies: REQ_SYS_001

   Replay 10 nuScenes-front scenes through the full ROS 2 graph and record
   sensor-to-object-list latency; pass if p99 <= 100 ms.

.. test:: Wheel-odometry speed accuracy
   :id: TEST_SYS_004
   :status: passed (nuScenes-mini)
   :verifies: REQ_SYS_004

   Calibrate the effective wheel radius and wheel-message delay on the training scenes
   (``tools/ego/can_speed_study.py``), then compute the speed RMSE of the rear-wheel
   odometry against the localisation speed on the validation scenes while moving
   (> 1 m/s). Pass if RMSE <= 0.1 m/s. nuScenes-mini result: 0.081 m/s (scene-0916:
   0.102 m/s, borderline); to be confirmed on the full validation split.

.. test:: Doppler compensation, stationary-target residual
   :id: TEST_SYS_005
   :status: passed (nuScenes-mini)
   :verifies: REQ_SYS_005

   For every front-radar scan while moving, estimate the sensor velocity with RANSAC
   (``tools/ego/radar_comp_diagnostic.py``), compensate all detections, and compute the
   RMS radial velocity of the stationary (inlier) detections. Pass if RMS <= 0.1 m/s.
   nuScenes-mini result: 0.087 m/s (the dataset's own compensation: 0.183 m/s).
