// Conversions from raw vehicle signals to EKF measurements (C++ counterparts of
// perception/rcf/ego/can_signals.py and vehicle_model.py). Calibration values come from the Week 3 studies.
#pragma once

#include <cmath>

namespace rcf::ego {

struct VehicleCalibration {
  double wheel_radius_m = 0.302;     // effective rolling radius (fitted, tyre spec 0.310 m)
  double wheel_delay_s = 0.0;        // CAN wheel-speed message delay (subtracted from the stamp)
  double steering_ratio = 15.01;     // steering wheel / road wheel
  double steering_offset_rad = 0.0157;  // steering-wheel angle for straight driving (0.9 deg)
  double wheelbase_m = 2.588;        // Renault Zoe
  double imu_sign = 1.0;             // IMU yaw-rate sign convention
};

inline double rpmToMps(double rpm, double radius_m) { return rpm * 2.0 * M_PI * radius_m / 60.0; }

// Curvature of the kinematic bicycle model: kappa = tan(delta_front) / L.
inline double steeringToCurvature(double steering_wheel_rad, const VehicleCalibration& c) {
  return std::tan((steering_wheel_rad - c.steering_offset_rad) / c.steering_ratio) / c.wheelbase_m;
}

}  // namespace rcf::ego
