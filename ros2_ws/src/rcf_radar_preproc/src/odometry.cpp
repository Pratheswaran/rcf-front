#include "rcf_radar_preproc/odometry.hpp"

#include <algorithm>
#include <cmath>

namespace rcf::radar {

void EgoOdometry::add(double t, double v, double yaw_rate) {
  if (poses_.empty()) {
    poses_.push_back({t, 0.0, 0.0, 0.0});
  } else {
    const Pose2D& p = poses_.back();
    const double dt = t - p.t;
    if (dt <= 0.0) return;
    const double yaw = p.yaw + 0.5 * (last_r_ + yaw_rate) * dt;
    const double ds = 0.5 * (last_v_ + v) * dt;
    const double yaw_mid = 0.5 * (p.yaw + yaw);
    poses_.push_back({t, p.x + ds * std::cos(yaw_mid), p.y + ds * std::sin(yaw_mid), yaw});
  }
  last_v_ = v;
  last_r_ = yaw_rate;
  while (poses_.size() > 2 && poses_.front().t < t - horizon_s_) poses_.pop_front();
}

std::optional<Pose2D> EgoOdometry::poseAt(double t) const {
  if (poses_.empty() || t < poses_.front().t) return std::nullopt;
  const Pose2D& last = poses_.back();
  if (t >= last.t) {  // extrapolate with the last twist
    const double dt = t - last.t;
    const double yaw = last.yaw + last_r_ * dt;
    const double yaw_mid = 0.5 * (last.yaw + yaw);
    return Pose2D{t, last.x + last_v_ * dt * std::cos(yaw_mid), last.y + last_v_ * dt * std::sin(yaw_mid), yaw};
  }
  const auto it = std::lower_bound(poses_.begin(), poses_.end(), t,
                                   [](const Pose2D& p, double tt) { return p.t < tt; });
  if (it->t == t) return *it;
  const Pose2D& b = *it;
  const Pose2D& a = *(it - 1);
  const double w = (t - a.t) / (b.t - a.t);
  return Pose2D{t, a.x + w * (b.x - a.x), a.y + w * (b.y - a.y), a.yaw + w * (b.yaw - a.yaw)};
}

Eigen::Matrix4d EgoOdometry::toMatrix(const Pose2D& p) {
  Eigen::Matrix4d m = Eigen::Matrix4d::Identity();
  m(0, 0) = std::cos(p.yaw);
  m(0, 1) = -std::sin(p.yaw);
  m(1, 0) = std::sin(p.yaw);
  m(1, 1) = std::cos(p.yaw);
  m(0, 3) = p.x;
  m(1, 3) = p.y;
  return m;
}

}  // namespace rcf::radar
