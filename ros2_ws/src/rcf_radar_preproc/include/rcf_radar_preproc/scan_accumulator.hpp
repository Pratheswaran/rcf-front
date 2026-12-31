// Keeps the last radar scans and produces the accumulated, ego-motion and Doppler compensated cloud in
// the ego frame at the newest scan's time, using poses from EgoOdometry (dead-reckoned ego twist).
#pragma once

#include <Eigen/Dense>

#include <cstdint>
#include <deque>
#include <optional>

#include "rcf_radar_preproc/accumulate.hpp"
#include "rcf_radar_preproc/odometry.hpp"

namespace rcf::radar {

struct ScanInput {
  std::int64_t timestamp_us = 0;
  Eigen::MatrixX3d xyz;      // radar frame
  Eigen::VectorXd vx_comp, vy_comp, rcs;
};

struct AccumulatedOutput {
  std::int64_t timestamp_us = 0;   // newest scan time (the cloud's reference time)
  Eigen::MatrixX3d xyz;            // ego frame
  Eigen::MatrixX2d v_ego;          // compensated velocity rotated into the ego frame
  Eigen::VectorXd rcs, age_s;
  int scans_used = 0;
};

class ScanAccumulator {
 public:
  explicit ScanAccumulator(const Eigen::Matrix4d& ego_from_radar, int max_scans = 5, double max_age_s = 0.5)
      : ego_from_radar_(ego_from_radar), max_scans_(max_scans), max_age_s_(max_age_s) {}

  // Add the newest scan and accumulate it with the kept ones. Returns nullopt if odometry cannot give a
  // pose for the new scan yet (no twist received before it).
  std::optional<AccumulatedOutput> addScan(ScanInput scan, const EgoOdometry& odom);

  // Sensor mounting (e.g. from the transform tree). Changing it drops the kept scans: scans measured with
  // different calibrations must not be mixed.
  void setMount(const Eigen::Matrix4d& ego_from_radar);
  const Eigen::Matrix4d& mount() const { return ego_from_radar_; }

 private:
  Eigen::Matrix4d ego_from_radar_;
  int max_scans_;
  double max_age_s_;
  std::deque<ScanInput> kept_;   // newest first
};

}  // namespace rcf::radar
