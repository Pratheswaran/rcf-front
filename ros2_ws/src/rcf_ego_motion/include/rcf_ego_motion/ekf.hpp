// Speed / yaw-rate extended Kalman filter (C++ port of perception/rcf/ego/ekf.py, verified against
// golden files written by tools/golden/make_ekf_golden.py).
//
// State x = [v, yaw_rate, accel, gyro_bias]; measurements: wheel speed (v), IMU yaw rate
// (yaw_rate + bias), kinematic bicycle constraint (0 = yaw_rate - kappa * v, kappa = tan(delta) / L).
#pragma once

#include <Eigen/Dense>

#include <vector>

namespace rcf::ego {

struct EkfNoise {
  double accel_jerk = 2.0;   // m/s^3
  double yaw_acc = 0.5;      // rad/s^2
  double bias_walk = 1e-4;   // rad/s / sqrt(s)
  double wheel = 0.05;       // m/s
  double imu = 0.01;         // rad/s
  double bicycle = 0.02;     // rad/s
  double gate = 5.0;         // Mahalanobis gate (sigma) for outlier rejection
};

enum class MeasKind { kWheel = 0, kImu = 1, kBicycle = 2 };

struct MeasEvent {
  double t;
  MeasKind kind;
  double value;  // NaN values are skipped
};

class SpeedYawEkf {
 public:
  explicit SpeedYawEkf(const EkfNoise& noise = {}, double v0 = 0.0);

  void predict(double dt);
  bool updateWheel(double v_meas);
  bool updateImu(double yaw_rate_meas);
  bool updateBicycle(double kappa);

  const Eigen::Vector4d& state() const { return x_; }
  const Eigen::Matrix4d& covariance() const { return p_; }
  void setSpeed(double v, double var) { x_(0) = v; p_(0, 0) = var; }

 private:
  bool update(double z, double h, const Eigen::Vector4d& H, double sigma);
  EkfNoise n_;
  Eigen::Vector4d x_;
  Eigen::Matrix4d p_;
};

struct EkfOutput {
  double t;
  Eigen::Vector4d x;
  Eigen::Vector4d std;
};

struct EkfUse {
  bool wheel = true, imu = true, bicycle = true;
};

// Streaming filter, one event at a time (used by the ROS 2 node and by runEkf, so the golden tests verify
// exactly the code that runs on the vehicle). Waits for the first wheel speed (initialises v from it),
// then predicts to each event time and applies it. Returns true and fills `out` for a processed event.
class EkfStream {
 public:
  explicit EkfStream(const EkfNoise& noise = {}, EkfUse use = {}) : noise_(noise), use_(use), ekf_(noise) {}
  bool process(const MeasEvent& e, EkfOutput* out);
  bool started() const { return started_; }
  const SpeedYawEkf& filter() const { return ekf_; }

 private:
  EkfNoise noise_;
  EkfUse use_;
  SpeedYawEkf ekf_;
  bool started_ = false;
  double t_prev_ = 0.0;
};

// Batch helper over time-sorted events (one output per processed event).
std::vector<EkfOutput> runEkf(const std::vector<MeasEvent>& events, const EkfNoise& noise = {}, EkfUse use = {});

}  // namespace rcf::ego
