#include "rcf_radar_preproc/scan_accumulator.hpp"

#include <utility>
#include <vector>

namespace rcf::radar {

std::optional<AccumulatedOutput> ScanAccumulator::addScan(ScanInput scan, const EgoOdometry& odom) {
  const double t_new = static_cast<double>(scan.timestamp_us) * 1e-6;
  const auto pose_new = odom.poseAt(t_new);
  if (!pose_new) return std::nullopt;
  kept_.push_front(std::move(scan));

  // keep at most max_scans, none older than max_age, and only scans odometry can still place
  std::vector<RadarScan> scans;
  std::deque<ScanInput> still_kept;
  for (auto& s : kept_) {
    const double t = static_cast<double>(s.timestamp_us) * 1e-6;
    if (static_cast<int>(scans.size()) >= max_scans_ || t_new - t > max_age_s_) break;
    const auto p = odom.poseAt(t);
    if (!p) break;
    scans.push_back({s.xyz, s.vx_comp, s.vy_comp, s.timestamp_us, ego_from_radar_, EgoOdometry::toMatrix(*p)});
    still_kept.push_back(std::move(s));
  }
  kept_ = std::move(still_kept);

  const std::int64_t t_ref = kept_.front().timestamp_us;
  const AccumulatedCloud cloud = accumulate(scans, EgoOdometry::toMatrix(*pose_new), t_ref,
                                            AccumMode::kEgoVelocity);
  AccumulatedOutput out;
  out.timestamp_us = t_ref;
  out.xyz = cloud.xyz;
  out.age_s = cloud.age_s;
  out.scans_used = static_cast<int>(scans.size());
  const Eigen::Index n = cloud.xyz.rows();
  out.v_ego.resize(n, 2);
  out.rcs.resize(n);
  const Eigen::Matrix2d rot = ego_from_radar_.topLeftCorner<2, 2>();
  Eigen::Index row = 0;
  for (const ScanInput& k : kept_) {   // same order as the accumulated cloud (newest first)
    for (Eigen::Index i = 0; i < k.xyz.rows(); ++i, ++row) {
      out.v_ego.row(row) = (rot * Eigen::Vector2d(k.vx_comp(i), k.vy_comp(i))).transpose();
      out.rcs(row) = k.rcs.size() ? k.rcs(i) : 0.0;
    }
  }
  return out;
}

void ScanAccumulator::setMount(const Eigen::Matrix4d& ego_from_radar) {
  ego_from_radar_ = ego_from_radar;
  kept_.clear();
}

}  // namespace rcf::radar
