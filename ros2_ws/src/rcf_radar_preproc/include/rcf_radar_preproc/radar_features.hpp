// Radar input features for the fusion model (C++ port of perception/rcf/data/radar_features.py).
//
// (N, 8) rows: x y z rcs vx vy age dyn_prop, in the ego frame at a reference time (the camera image):
// points moved with ego motion + Doppler (accumulate, mode EgoVelocity), compensated velocity rotated into
// the reference frame, age = seconds before the reference. This is the training cache recipe; measured
// costs of deviating (tools/eval/radar_skew.py, full val): reference = newest scan instead of camera
// -1.96 mAP pt, dyn_prop missing -0.49 pt / VRU recall -1.4 pt.
//
// selectCausal: the newest scan at or before the reference and up to max_scans - 1 older ones; a live node
// cannot use the scan after the image that the nuScenes keyframe selection picks (-0.50 pt, accepted).
#pragma once

#include <Eigen/Dense>

#include <cstdint>
#include <vector>

namespace rcf::radar {

struct FeatureScan {
  std::int64_t timestamp_us = 0;
  Eigen::MatrixX3d xyz;                  // radar frame
  Eigen::VectorXd rcs, vx_comp, vy_comp, dyn_prop;
  Eigen::Matrix4d ego_from_radar = Eigen::Matrix4d::Identity();
  Eigen::Matrix4d world_from_ego = Eigen::Matrix4d::Identity();   // ego pose at this scan's time
};

using RadarFeatures = Eigen::Matrix<double, Eigen::Dynamic, 8, Eigen::RowMajor>;

// timestamps newest first -> indices of the selected scans (newest first); empty if no scan <= ref.
std::vector<std::size_t> selectCausal(const std::vector<std::int64_t>& timestamps_newest_first, std::int64_t ref_us,
                                      int max_scans);

// scans newest first (already selected) -> features in the ego frame at ref_us (pose world_from_ref).
RadarFeatures buildFeatures(const std::vector<FeatureScan>& scans, const Eigen::Matrix4d& world_from_ref,
                            std::int64_t ref_us);

}  // namespace rcf::radar
