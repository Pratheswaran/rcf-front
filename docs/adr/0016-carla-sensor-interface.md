# ADR-0016: How simulated sensors are mapped onto the production interface

- **Status:** Accepted
- **Date:** 2026-12-30

## Context
The production nodes (radar_preproc, ego_motion, fusion_trt, safety_monitor, tracker, aeb_demo) must run on
CARLA unchanged. A 30 s recording of CARLA 0.9.16's native ROS 2 output (`tools/carla/record_sim_bag.sh`,
summarised by `tools/carla/inspect_sim_bag.py`) and the real nuScenes front sensors
(`tools/carla/nuscenes_sensor_reference.py`, v1.0-mini: 2,635 radar scans, 158,536 detections) give:

| Item | CARLA native ROS 2 | Production interface (nuScenes) |
|---|---|---|
| Camera image | 1600x900 `bgra8`, raw, 10 Hz | JPEG on `/camera/front/image/compressed` |
| Camera calibration | `camera_info` fx = 39,045 px (wrong; 64 deg at 1600 px is about 1,280 px), centre 800, 450 | fx 1,266.4, centre 816.3, 491.5, horizontal FOV 64.56 deg |
| Radar fields | x y z velocity azimuth altitude depth (velocity radial, relative, negative = closing; verified: all static returns negative, spread = ego speed x cos(azimuth)) | x y z rcs vx vy vx_comp vy_comp dyn_prop |
| Radar density | about 128 detections per scan | median 62 per scan, median range 47 m |
| RCS | not simulated | median 6.5 dBsm (p10 0.0, p90 18.5) |
| dyn_prop | not simulated | stationary 68.1 %, stationary candidate 21.9 % (compensated speed p50 about 0.1 m/s), moving 4.3 %, oncoming 2.7 %, crossing 2.9 % (moving classes p50 2.7-7.1 m/s) |
| Vehicle signals | none (only an IMU sensor can be enabled) | wheel speeds, steering angle, IMU yaw rate on `/vehicle/*` |
| Frames | `ego -> front_camera / front_radar / imu`, no world pose | `base_link -> cam_front / radar_front`, base_link = rear-axle centre |
| Mounting | chosen by eye | radar (3.412, 0.0, 0.50) m, yaw 0.2 deg; camera (1.701, 0.016, 1.511) m, level |

## Decision
1. **Mounting:** camera and radar are placed at the nuScenes positions relative to the CARLA vehicle's rear
   axle (taken from its physics model at spawn). CARLA is left-handed (y to the right), so lateral offsets
   and yaw change sign when converting. The camera uses a 64.56 deg field of view at 1600x900.
2. **Camera:** the adapter converts BGRA to RGB, encodes JPEG and publishes it with the simulation stamp.
   CARLA's `camera_info` is ignored; the adapter publishes K from the field of view (fx = fy = 800 /
   tan(fov/2), centre 800, 450). The model receives K, so the geometry is right; the principal point
   differs from nuScenes by about (16, 41) px, which only shifts where the horizon sits in the image.
3. **Radar velocity:** compensated radial velocity v_comp = v_meas + (v_sensor . u), with u the unit
   vector to the detection and v_sensor the sensor's velocity from the vehicle speed and yaw rate
   (`/vehicle/twist`, as a real radar ECU receives them over CAN). (vx_comp, vy_comp) = v_comp * u_xy, as in
   nuScenes; vx, vy = v_meas * u_xy.
4. **RCS:** constant 6.5 dBsm (the real median). It carries no information in simulation, so the model
   cannot use RCS to separate object types there.
5. **dyn_prop:** |v_comp| < 1.0 m/s -> 1 stationary; otherwise v_comp > 0 -> 0 moving, v_comp < 0 -> 2
   oncoming. The real classes "stationary candidate", "crossing" and "stopped" cannot be derived and are
   not produced.
6. **Radar density:** CARLA's radar `points_per_second` is tuned until the median detections per scan is
   close to 62, checked by measurement.
7. **Vehicle signals:** the simulation driver publishes wheel speeds (rpm), steering-wheel angle and IMU yaw
   rate on the production topics from the CARLA vehicle state, stamped with simulation time. ego_motion
   gets a calibration file for the simulated vehicle (wheel radius and wheelbase from CARLA's physics
   model); no production code changes.
8. **Time:** all messages carry simulation time and the nodes run with `use_sim_time`, so watchdog timeouts
   (ADR-0013) are measured in simulated time whatever the real-time factor.

## Consequences
- The production nodes see the same topics, fields and frames as in replay.
- Simulation does not test perception accuracy (ADR-0005); RCS and the motion classes are simplified, and
  CARLA images differ from real ones. Simulation results are about system behaviour, timing and degraded
  modes.
- Each rule is checked by an adapter test on the recorded bag before closed-loop runs.

## Alternatives considered
- **Pass CARLA's camera_info through:** rejected; its focal length is about 30x too large.
- **Random RCS drawn from the real distribution:** rejected; it adds noise that looks like information.
- **Ground-truth ego velocity for radar compensation:** rejected; the real radar uses CAN vehicle speed, and
  using the same signals keeps sensor and ego-motion errors consistent.
