// Radar Doppler ego-velocity, lever-arm correction and Doppler compensation.
// C++ port of perception/rcf/ego/radar_ego.py (reference implementation), verified against golden
// files written by tools/golden/make_radar_ego_golden.py (ADR-0007).
//
// Physics (2D, radar frame, x forward, y left): a stationary target in unit direction u is seen with
// radial velocity v_r = -u . v_s, where v_s is the radar sensor's velocity. RANSAC over point pairs
// rejects moving targets and clutter; the lever arm turns sensor velocity into ego-origin velocity.
#pragma once

#include <Eigen/Dense>

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

namespace rcf::ego {

struct RansacParams {
  double threshold = 0.25;        // m/s: max |v_r + u . v_s| for an inlier
  int iterations = 60;            // random pairs tried (ignored when pairs are replayed)
  int min_inliers = 6;
  double min_inlier_ratio = 0.3;  // reject fits where most returns are moving (traffic jam)
};

struct RadialGeometry {
  Eigen::MatrixX2d u;   // unit line-of-sight vectors (N x 2)
  Eigen::VectorXd vr;   // radial velocities (N)
};

struct RansacResult {
  bool valid = false;
  Eigen::Vector2d v_s = Eigen::Vector2d::Zero();  // sensor velocity, radar axes (valid only)
  std::vector<bool> inliers;                      // final inlier mask (N)
  int n_inliers() const;
};

using IndexPairs = std::vector<std::pair<int, int>>;

// Unit line-of-sight vectors and radial velocities from point positions and velocity fields.
RadialGeometry radialGeometry(const Eigen::VectorXd& x, const Eigen::VectorXd& y,
                              const Eigen::VectorXd& vx, const Eigen::VectorXd& vy);

// Least-squares sensor velocity from v_r = -u . v_s (rows of u / entries of vr where mask is true).
Eigen::Vector2d fitSensorVelocity(const Eigen::MatrixX2d& u, const Eigen::VectorXd& vr,
                                  const std::vector<bool>& mask);

// Robust sensor velocity. With `replay` set, the given index pairs are tried in order instead of random
// ones (used by the golden-output tests); otherwise pairs are drawn from a generator seeded with `seed`.
RansacResult ransacSensorVelocity(const Eigen::MatrixX2d& u, const Eigen::VectorXd& vr,
                                  const RansacParams& params = {},
                                  const std::optional<IndexPairs>& replay = std::nullopt,
                                  std::uint32_t seed = 0);

// Remove the lever-arm effect: sensor velocity (in ego axes) -> velocity of the ego origin.
Eigen::Vector2d sensorToEgoVelocity(const Eigen::Vector2d& v_s_ego_axes, const Eigen::Vector2d& mount_xy,
                                    double yaw_rate);

// Ego-motion-compensated radial velocity (stationary targets -> about 0).
Eigen::VectorXd compensateRadial(const Eigen::MatrixX2d& u, const Eigen::VectorXd& vr,
                                 const Eigen::Vector2d& v_s);

}  // namespace rcf::ego
