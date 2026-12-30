// Frame conversions between the detector / output frame (base_link at the frame time) and the tracker's
// world frame (the "odom" frame of the dead-reckoned ego pose), and the output fields of a track.
// ROS-free so it is unit-tested in CI; mirrored line by line in tools/replay/check_tracker.py.
#pragma once

#include <Eigen/Dense>

#include <cstdint>

#include "rcf_tracker/tracker.hpp"

namespace rcf::track {

struct EgoPose {
  double x, y, yaw;   // world_from_base_link (planar)
};

struct TtcParams {
  double ego_front_x = 3.4;          // base_link (rear axle) to front bumper, m
  double corridor_half_width = 1.0;  // m
};

// One track expressed in base_link at the pose's time.
struct TrackOut {
  std::uint32_t id;
  int cls;
  bool confirmed;
  int age;
  double existence;
  double x, y, yaw;           // position, box heading
  double vx, vy, yaw_rate;    // velocity over ground
  double length, width, height;
  Eigen::Matrix2d pos_cov, vel_cov;
  double ttc;                 // s, +inf if not closing in on the ego corridor
};

// Detection given in base_link (position, ground velocity, box yaw) -> world frame.
Det detToWorld(const Det& d, const EgoPose& p);

// World velocity covariance of a track: CV directly, CTRV through the Jacobian of (v cos yaw, v sin yaw).
Eigen::Matrix2d velocityCovariance(const Track& tr);

// Track -> base_link. ego_v / ego_yaw_rate: ego twist used for the time-to-collision; the relative velocity
// in the rotating ego frame is R^T (v_obj - v_ego) - omega x r, so rel_vx = vx_obj - v_ego + omega * y.
TrackOut trackToBase(const Track& tr, const EgoPose& p, double ego_v, double ego_yaw_rate,
                     const TtcParams& ttc = {});

}  // namespace rcf::track
