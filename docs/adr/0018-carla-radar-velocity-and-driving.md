# ADR-0018: Correct CARLA's radar velocity, drop start-up artefacts, drive with an own controller

- **Status:** Accepted (adds rules 11-13 to ADR-0016)
- **Date:** 2026-12-30

## Context
First closed-loop slice (`tools/carla/run_sim_ego_check.sh`): CARLA + simulation driver
(`tools/carla/sim_driver.py`) + the unchanged C++ `ego_motion_node`, recorded and analysed by
`tools/carla/sim_ego_check.py`, `sim_diagnose.py` and `error_windows.py` (Town04, 90 s).

1. **Radar velocity is twice the true value.** Against the radial velocity a static target must show given
   the true ego motion, CARLA's radar reported 1.996 (3-6 m/s) and 1.998 (6-9 m/s) times the correct value.
   Cause, from CARLA 0.9.16 `Radar.cpp`: velocity = (position now - position at the previous radar scan)
   / DeltaTime of ONE simulation tick. With `sensor_tick` 0.1 s and a 0.05 s tick the displacement spans two
   ticks. The same DeltaTime sets the rays per scan (points_per_second x 0.05 s = 200). The first scan after
   spawn compares against a position from before the sensor was attached (119 values above 100 m/s).
   After scaling by tick / sensor_tick the ratio is 1.0 and no value above 100 m/s remains.
2. **CARLA's autopilot is an unrealistic driver.** The traffic-manager autopilot pulsed the steering wheel
   between about -5 and -50 deg, up to 45 deg within one 0.05 s tick (900 deg/s); the car really wobbled
   (truth yaw rate -1 to -6 deg/s). One run ended in an unexplained hard stop (yaw rate -80 deg/s).
3. **Start-up transients.** Vehicle geometry read one tick after spawn was wrong (car still dropping:
   road -0.27 m, tyre model -0.09 m); after 2 s of settling the bounding box, tyre model and road projection
   agree within 5 mm. CARLA's own vehicle speed jumped 5.3 -> 8.3 m/s in one tick at t = 1.55 s (60 m/s2).

With the corrections below (own controller at 15 m/s, 0 collisions, largest steering step 2.7 deg per tick):
ego_motion vs simulator truth, speed RMSE 0.0007 m/s after the first 6 s (0.168 m/s including the
t = 1.55 s jump), yaw-rate RMSE 0.13 deg/s over the whole run; camera and signal stamps identical on
900/900 frames.

## Decision
11. The adapter multiplies CARLA radar velocity by (simulation tick / radar sensor_tick), both taken from
    the configuration, drops the first radar scan after spawn and drops any detection above 100 m/s.
12. Simulation runs are driven by the driver's own controller (pure pursuit on the lane centre,
    steering-wheel rate limit 360 deg/s, PI speed control), not by CARLA's autopilot. Scenario actors other
    than the ego vehicle may use the autopilot.
13. The vehicle settles for 2 s before its geometry is read, and KPIs exclude the first 6 s after the ego
    vehicle starts moving (start-up transients of the simulator, not of the system under test).

## Consequences
- Radar compensation (ADR-0016 rule 3) and dyn_prop (rule 5) now work on correct velocities; without the
  fix every static object would look like oncoming traffic at the ego speed.
- The ego_motion result is a wiring check (signals, signs, calibration, timing), not an accuracy claim:
  simulated wheel speeds and IMU have no noise and no slip. Real-data accuracy is the Week 3 result.
- If CARLA fixes the radar timing in a later version, rule 11 must be re-measured, not assumed.

## Alternatives considered
- **Radar sensor_tick equal to the simulation tick (20 Hz):** removes the factor but makes the radar run at
  20 Hz instead of about 13 Hz (nuScenes), shortening the 5-scan accumulation window; rejected.
- **Fixed factor 0.5:** rejected; the factor follows from the two settings and is computed from them.
- **Keep the autopilot and low-pass the steering signal:** rejected; the car itself wobbles, so filtering
  the signal would hide real but unrealistic motion.
