// Radar health checks from vehicle dynamics (Week 13+, v1.1): CAN-vs-radar ego-speed consistency
// (REQ_SYS_008) and online radar yaw-misalignment estimation (REQ_SYS_007).
// C++ port of perception/rcf/ego/consistency.py and perception/rcf/ego/misalignment.py (reference
// implementations), verified against golden files written by tools/golden/make_radar_health_golden.py.
#pragma once

#include <Eigen/Dense>

#include <cstddef>
#include <vector>

namespace rcf::ego {

// --- REQ_SYS_008 -------------------------------------------------------------------------------------
// INCONSISTENT when |v_can - v_radar| > threshold continuously for longer than hold_s; cleared after the
// speeds agree for clear_s (hysteresis). A radar gap longer than max_gap_s restarts both timers: missing
// data is not evidence of disagreement. NaN inputs are ignored (state unchanged).
enum class Consistency { OK = 0, PENDING = 1, INCONSISTENT = 2 };

struct ConsistencyParams {
  double threshold_mps = 0.5;
  double hold_s = 1.0;
  double clear_s = 1.0;
  double max_gap_s = 0.5;
};

class ConsistencyMonitor {
 public:
  explicit ConsistencyMonitor(const ConsistencyParams& p = ConsistencyParams{}) : p_(p) {}
  Consistency update(double t, double v_can, double v_radar);
  Consistency state() const { return state_; }

 private:
  ConsistencyParams p_;
  Consistency state_ = Consistency::OK;
  bool has_bad_ = false, has_good_ = false, has_last_ = false;
  double bad_since_ = 0.0, good_since_ = 0.0, last_t_ = 0.0;
};

// --- REQ_SYS_007 -------------------------------------------------------------------------------------
// Sensor velocity in the radar frame predicted from vehicle signals (no lateral velocity at the rear axle).
Eigen::Vector2d expectedSensorVelocity(double v_ego_x, double yaw_rate, const Eigen::Vector2d& mount_xy,
                                       const Eigen::Matrix2d& r_ego_radar);

// Per-scan misalignment estimate (rad): angle(expected) - angle(measured), wrapped to [-pi, pi).
double scanAngle(const Eigen::Vector2d& v_expected, const Eigen::Vector2d& v_measured);

// Weighted median as in the Python reference: sort by value, first value whose cumulative weight reaches half.
double weightedMedian(const std::vector<double>& values, const std::vector<double>& weights);

struct MisalignmentParams {
  double min_speed_mps = 3.0;
  double max_yaw_rate = 10.0 * 3.14159265358979323846 / 180.0;   // rad/s
  double max_abs_angle = 10.0 * 3.14159265358979323846 / 180.0;  // rad
};

// Robust combination over scans: weighted median of the per-scan angles, weight = speed^2 (angle noise ~ 1/speed),
// only scans with enough speed and moderate yaw rate.
class MisalignmentEstimator {
 public:
  explicit MisalignmentEstimator(const MisalignmentParams& p = MisalignmentParams{}) : p_(p) {}
  bool update(double angle, double speed, double yaw_rate);   // true if the scan was used
  std::size_t count() const { return samples_.size(); }
  double estimate() const;                                     // NaN before the first used scan

 private:
  MisalignmentParams p_;
  struct Sample {
    double angle, weight;
  };
  std::vector<Sample> samples_;
};

}  // namespace rcf::ego
