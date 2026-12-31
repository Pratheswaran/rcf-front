// Multi-object tracker (C++ port of perception/rcf/track/tracker.py, the configuration chosen on validation
// half A and reported on half B in Week 10: conformal measurement noise, 2-of-3 confirmation, no coasting
// in the output). World (odometry) frame; the node converts to and from base_link.
#pragma once

#include <Eigen/Dense>

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "rcf_tracker/ukf.hpp"

namespace rcf::track {

struct Det {
  double x, y, vx, vy;
  int cls;
  double score, pos_var, vel_var;
  double length = 4.5, width = 1.9, height = 1.6, yaw = 0.0;
};

struct TrackerParams {
  std::array<double, 4> sigma_a{3.0, 2.0, 1.5, 2.5};   // m/s^2 per class (car, truck_bus, pedestrian, cyclist)
  std::array<double, 4> sigma_w{0.6, 0.4, 0.6, 1.0};   // rad/s^2 (pedestrians use CV, value unused)
  int confirm_hits = 2;
  int confirm_window = 3;
  int max_misses_tentative = 1;
  int max_misses_confirmed = 3;
  double miss_penalty = 1.0;
  double gate = 9.21;                                  // chi2(2 dof, 0.99)
};

class Track {
 public:
  Track(const Det& d, double t, std::uint32_t id);
  void predict(double t, const TrackerParams& p);
  double positionGateDistance(const Det& d);
  void update(const Det& d);
  void miss(const TrackerParams& p);

  double existence() const;
  Eigen::Vector2d position() const { return kf->x.head<2>(); }
  Eigen::Vector2d velocity() const;
  double yawRate() const { return cv ? 0.0 : kf->x(4); }

  std::uint32_t id;
  int cls;
  bool cv;               // constant-velocity model (pedestrians), else CTRV
  double t;
  double length, width, height, box_yaw;
  int hits = 1, misses = 0, age = 1;
  bool confirmed = false;
  double logit;
  std::unique_ptr<Ukf> kf;

 private:
  Ukf::Hx h() const;
};

class Tracker {
 public:
  explicit Tracker(const TrackerParams& p = {}) : p_(p) {}
  const std::vector<Track>& step(double t, const std::vector<Det>& dets);
  const std::vector<Track>& tracks() const { return tracks_; }

 private:
  TrackerParams p_;
  std::vector<Track> tracks_;
  std::uint32_t next_id_ = 1;
};

// Time until the object reaches the ego front if it is in the ego corridor and closing (else +inf).
// rel_x, rel_y, rel_vx: position and velocity relative to the ego in base_link (x forward).
double timeToCollision(double rel_x, double rel_y, double rel_vx, double length, double width,
                       double ego_front_x = 3.4, double corridor_half_width = 1.0);

}  // namespace rcf::track
