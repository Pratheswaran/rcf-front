// Multi-scan radar accumulation with ego-motion and Doppler compensation.
// C++ port of perception/rcf/data/radar_accum.py (accumulate), verified against golden files written by
// tools/golden/make_radar_accum_golden.py (ADR-0007).
//
// Older scans are moved to the camera time: ego motion through the world frame (correct for static
// objects), and in mode EgoVelocity each point is also propagated by its ego-motion-compensated Doppler
// velocity times its age (moving objects). Mode None stacks naively (reference for how much it matters).
#pragma once

#include <Eigen/Dense>

#include <cstdint>
#include <vector>

namespace rcf::radar {

enum class AccumMode { kNone = 0, kEgo = 1, kEgoVelocity = 2 };

struct RadarScan {
  Eigen::MatrixX3d xyz;            // points in the radar frame (N x 3)
  Eigen::VectorXd vx_comp;         // ego-motion-compensated velocity, radar frame (N)
  Eigen::VectorXd vy_comp;
  std::int64_t timestamp_us = 0;
  Eigen::Matrix4d ego_from_radar = Eigen::Matrix4d::Identity();   // sensor mounting
  Eigen::Matrix4d world_from_ego = Eigen::Matrix4d::Identity();   // ego pose at this scan's time
};

struct AccumulatedCloud {
  Eigen::MatrixX3d xyz;   // ego frame at camera time (N x 3)
  Eigen::VectorXd age_s;  // seconds before the camera image (positive = older)
};

// scans newest first (scans[0] is the reference mounting for mode None).
AccumulatedCloud accumulate(const std::vector<RadarScan>& scans, const Eigen::Matrix4d& world_from_ego_cam,
                            std::int64_t cam_timestamp_us, AccumMode mode = AccumMode::kEgoVelocity);

}  // namespace rcf::radar
