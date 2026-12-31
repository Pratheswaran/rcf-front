Interface control document (ICD)
================================

Topics between the RCF-Front nodes as implemented (Week 10). Frames: ``base_link`` = vehicle frame (x
forward, y left, z up, origin at the rear axle as in nuScenes); all stamps are sensor times, not receive
times. Rates are those of the nuScenes recordings used for replay.

.. list-table::
   :header-rows: 1
   :widths: 22 22 12 10 34

   * - Topic
     - Type
     - Producer -> consumer
     - Rate
     - Content and contract
   * - ``/vehicle/wheel_speeds``, ``/vehicle/imu``, ``/vehicle/steering``
     - sensor_msgs/JointState, Imu, JointState
     - vehicle (CAN) -> ego_motion
     - 50-100 Hz
     - wheel speeds (rpm, FL FR RL RR), IMU yaw rate (rad/s), steering-wheel angle (rad)
   * - ``/ego/twist``
     - geometry_msgs/TwistWithCovarianceStamped
     - ego_motion -> radar_preproc, tracker, AEB, safety_monitor (speed for the blockage check, ADR-0023)
     - per CAN measurement (~100 Hz)
     - speed (m/s, linear.x) and yaw rate (rad/s, angular.z) with variances; 20 ms reorder delay
   * - ``/radar/front/points``
     - sensor_msgs/PointCloud2
     - radar -> radar_preproc, safety_monitor (arrival only: stream watchdog)
     - 13 Hz
     - radar frame; fields x y z rcs vx_comp vy_comp dyn_prop (float32)
   * - ``/camera/front/image/compressed``, ``/camera/front/camera_info``
     - CompressedImage, CameraInfo
     - camera -> radar_preproc (stamp), fusion_trt, safety_monitor (image health, stream watchdog)
     - 12 Hz
     - original JPEG 1600x900; intrinsics of the original image
   * - ``/tf``, ``/tf_static``
     - tf2_msgs/TFMessage
     - calibration -> radar_preproc, fusion_trt
     - -
     - ``base_link -> radar_front``, ``base_link -> cam_front`` mountings
   * - ``/radar/front/features``
     - sensor_msgs/PointCloud2
     - radar_preproc -> fusion_trt, safety_monitor (point count)
     - one per image (one per scan while no camera frame arrives for 0.25 s, ADR-0025)
     - **model radar input**: ``base_link`` at the image time, stamped with the image time; fields x y z rcs vx
       vy age dyn_prop (float32), newest scans first; causal selection of up to 5 scans within 0.5 s
       (REQ_SYS_006; ``rcf_radar_preproc/radar_features.hpp``)
   * - ``/perception/objects``
     - rcf_msgs/DetectedObjectArray
     - fusion_trt -> tracker
     - one per image
     - detections with score >= 0.3: class, score, centre, yaw, size (l w h), velocity, 2x2 position and
       velocity covariance from the conformal 90 % radius of the class and range bin; ``model``: perception path
       (fusion, radar-only, camera-only, none) chosen from the monitor's mode on ``/safety/health`` (ADR-0025)
   * - ``/perception/detections``
     - visualization_msgs/MarkerArray
     - fusion_trt -> visualisation
     - one per image
     - the same objects as boxes, for Foxglove
   * - ``/perception/tracks``
     - rcf_msgs/TrackedObjectArray
     - tracker -> AEB demo
     - per image
     - REQ_SYS_013: track ID, class, existence probability, state, covariances, time-to-collision
       (straight corridor); confirmed tracks updated this frame (no coasting)
   * - ``/tracker/ego_odometry``
     - nav_msgs/Odometry
     - tracker -> replay check (debug)
     - per image
     - dead-reckoned pose (odom frame) and ego twist used for that frame
   * - ``/safety/health``
     - rcf_msgs/SensorHealth
     - safety monitor -> AEB demo, fusion_trt (fallback engine choice), diagnostics, replay check
     - per image, plus watchdog steps
     - active and single-frame mode, camera / radar lost, reasons, six camera metrics, frame change, radar
       point count, stream watchdog and frozen flags, share of stuck tiles and the ego speed used by the
       temporal blockage check (reason bit 16 cam_blocked, ADR-0023), ego-motion-lost and over-speed flags
       (REQ_SYS_016: either one -> UNAVAILABLE), processing time
   * - ``/safety/degraded``
     - std_msgs/Bool
     - safety monitor -> AEB demo
     - with every health message
     - true whenever the active mode is not NOMINAL: new AEB escalations capped at FCW (REQ_SYS_015);
       absent = nominal
   * - ``/diagnostics``
     - diagnostic_msgs/DiagnosticArray
     - safety monitor -> diagnostics tools
     - with every health message
     - OK (NOMINAL), WARN (DEGRADED / fallback), ERROR (UNAVAILABLE)
   * - ``/aeb/command``
     - rcf_msgs/AebCommand
     - AEB demo -> (demo output)
     - per image
     - state OFF/STANDBY/FCW/PARTIAL_BRAKE/FULL_BRAKE, critical track (oncoming objects > 2 m/s ignored),
       TTC along the curved ego path,
       required and requested deceleration, ego twist used. Demonstration consumer, not a production AEB

Latency budget (node processing, p99): ego_motion 2 ms, radar_preproc 5 ms, fusion_trt 30 ms, tracker 5 ms, aeb_demo 1 ms,
safety_monitor 3 ms (planned budget, not met: 22-24 ms in the Week 11 replay; with the half-size decode of
ADR-0024 4.5 ms per frame alone and 13.4 ms median during replay);
end to end <= 100 ms (REQ_SYS_001). Measured so far: ego_motion 0.5 ms max, radar_preproc 0.45 ms max per
cloud, fusion_trt 27.9 ms p99 (Week 9 report), tracker step 0.72-0.96 ms p99 (Week 10 replay).
