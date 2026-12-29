// Planar dead-reckoning from the ego twist (speed + yaw rate), as the radar node must do on a vehicle:
// there is no map pose, only the ego-motion estimate. Poses live in a local "odom" frame that starts at
// the first twist; only relative motion over the last fraction of a second matters for accumulation.
#pragma once

#include <Eigen/Dense>

#include <deque>
#include <optional>

namespace rcf::radar {

struct Pose2D {
  double t, x, y, yaw;
};

class EgoOdometry {
 public:
  explicit EgoOdometry(double horizon_s = 2.0) : horizon_s_(horizon_s) {}

  // Add a twist sample; integrates from the previous one (trapezoidal speed and yaw rate).
  // Samples older than the newest are ignored.
  void add(double t, double v, double yaw_rate);

  // Pose at time t: interpolated inside the history, extrapolated with the last twist after it,
  // nullopt before the first sample.
  std::optional<Pose2D> poseAt(double t) const;

  bool empty() const { return poses_.empty(); }
  double latestTime() const { return poses_.empty() ? 0.0 : poses_.back().t; }

  // 4x4 world_from_ego for a planar pose (z = 0).
  static Eigen::Matrix4d toMatrix(const Pose2D& p);

 private:
  double horizon_s_;
  std::deque<Pose2D> poses_;
  double last_v_ = 0.0, last_r_ = 0.0;
};

}  // namespace rcf::radar
