#include "rcf_ego_motion/radar_health.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace rcf::ego {

Consistency ConsistencyMonitor::update(double t, double v_can, double v_radar) {
  if (std::isnan(v_can) || std::isnan(v_radar)) return state_;   // missing data
  if (has_last_ && t - last_t_ > p_.max_gap_s) has_bad_ = has_good_ = false;   // gap: restart both timers
  last_t_ = t;
  has_last_ = true;
  if (std::abs(v_can - v_radar) > p_.threshold_mps) {
    has_good_ = false;
    if (!has_bad_) {
      bad_since_ = t;
      has_bad_ = true;
    }
    if (state_ != Consistency::INCONSISTENT)
      state_ = (t - bad_since_ > p_.hold_s) ? Consistency::INCONSISTENT : Consistency::PENDING;
  } else {
    has_bad_ = false;
    if (state_ == Consistency::INCONSISTENT) {
      if (!has_good_) {
        good_since_ = t;
        has_good_ = true;
      }
      if (t - good_since_ >= p_.clear_s) state_ = Consistency::OK;
    } else {
      state_ = Consistency::OK;
    }
  }
  return state_;
}

Eigen::Vector2d expectedSensorVelocity(double v_ego_x, double yaw_rate, const Eigen::Vector2d& mount_xy,
                                       const Eigen::Matrix2d& r_ego_radar) {
  const Eigen::Vector2d v_sensor_ego(v_ego_x - yaw_rate * mount_xy.y(), yaw_rate * mount_xy.x());
  return r_ego_radar.transpose() * v_sensor_ego;
}

double scanAngle(const Eigen::Vector2d& v_expected, const Eigen::Vector2d& v_measured) {
  constexpr double kPi = 3.14159265358979323846;
  const double d = std::atan2(v_expected.y(), v_expected.x()) - std::atan2(v_measured.y(), v_measured.x());
  double m = std::fmod(d + kPi, 2.0 * kPi);   // Python's % takes the sign of the divisor
  if (m < 0.0) m += 2.0 * kPi;
  return m - kPi;
}

double weightedMedian(const std::vector<double>& values, const std::vector<double>& weights) {
  if (values.empty()) return std::numeric_limits<double>::quiet_NaN();
  std::vector<std::size_t> order(values.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return values[a] < values[b]; });
  std::vector<double> c(values.size());
  double acc = 0.0;
  for (std::size_t i = 0; i < order.size(); ++i) {
    acc += weights[order[i]];
    c[i] = acc;
  }
  const double half = 0.5 * c.back();
  const auto it = std::lower_bound(c.begin(), c.end(), half);   // numpy searchsorted(side="left")
  const std::size_t k = std::min(static_cast<std::size_t>(it - c.begin()), c.size() - 1);
  return values[order[k]];
}

bool MisalignmentEstimator::update(double angle, double speed, double yaw_rate) {
  if (!std::isfinite(angle) || speed < p_.min_speed_mps || std::abs(yaw_rate) > p_.max_yaw_rate ||
      std::abs(angle) > p_.max_abs_angle)
    return false;
  samples_.push_back({angle, speed * speed});
  return true;
}

double MisalignmentEstimator::estimate() const {
  std::vector<double> a, w;
  a.reserve(samples_.size());
  w.reserve(samples_.size());
  for (const Sample& s : samples_) {
    a.push_back(s.angle);
    w.push_back(s.weight);
  }
  return weightedMedian(a, w);
}

}  // namespace rcf::ego
