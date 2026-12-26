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

.. test:: Radar yaw-misalignment detection with injected offsets
   :id: TEST_SYS_007
   :status: passed (nuScenes-mini)
   :verifies: REQ_SYS_007

   Replay every scene with at least 40 usable scans (speed > 3 m/s, yaw rate < 10 deg/s) with injected
   yaw offsets of 0, +/-0.5, +/-1, +/-2 and +/-3 deg (``tools/ego/misalignment_study.py``). Pass if every
   offset is estimated within 0.3 deg of the injected value (relative to the 0-deg baseline) within 30 s.
   nuScenes-mini result: all offsets recovered, convergence 0.1 to 8.3 s.

.. test:: CAN-vs-radar consistency with injected wheel faults
   :id: TEST_SYS_008
   :status: passed (nuScenes-mini)
   :verifies: REQ_SYS_008

   Inject five wheel-signal conditions per scene (nominal, tyre +8%, 2 s slip of +2 m/s, 0.6 s slip,
   frozen wheels) and run the monitor against radar Doppler speed (``tools/ego/consistency_study.py``).
   Pass if no condition is flagged unless the speeds differ by more than 0.5 m/s for longer than 1 s, and
   every such condition is flagged. nuScenes-mini result: 50/50 correct, 2 s slip flagged after 1.03 to 1.13 s.

.. test:: Four-class detection in the forward zone
   :id: TEST_SYS_009
   :status: passed (nuScenes trainval, val split)
   :verifies: REQ_SYS_009

   Train on the official nuScenes train split and evaluate on all 6,019 validation keyframes in the
   forward zone (0-50 m, +/-32 deg) with ``tools/train/train_bev.py`` (centre-distance AP at 0.5/1/2/4 m).
   Pass if every class (car, truck/bus, pedestrian, cyclist) is detected with AP > 0 and the fused model
   is reported per class. Result (fusion run B): car 0.679, truck/bus 0.266, pedestrian 0.321, cyclist 0.184.

.. test:: Vulnerable road user recall versus single-sensor baselines
   :id: TEST_SYS_010
   :status: passed (forward zone; corridor-only evaluation pending)
   :verifies: REQ_SYS_010

   Compute pedestrian + cyclist recall at <= 0.1 false positives per frame for the radar-only,
   camera-only and fused models on the same validation keyframes (``rcf/eval/detection.py``).
   Pass if the fused model exceeds both baselines. Result: fusion 0.312, camera 0.194, radar 0.118.
   Evaluated over the whole forward zone; the requirement's narrower driving corridor is an open item.
