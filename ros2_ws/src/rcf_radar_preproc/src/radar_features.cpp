#include "rcf_radar_preproc/radar_features.hpp"

#include <algorithm>

#include "rcf_radar_preproc/accumulate.hpp"

namespace rcf::radar {

std::vector<std::size_t> selectCausal(const std::vector<std::int64_t>& ts, std::int64_t ref_us, int max_scans) {
  std::vector<std::size_t> idx;
  for (std::size_t i = 0; i < ts.size(); ++i) {
    if (ts[i] <= ref_us) {
      for (std::size_t k = i; k < ts.size() && idx.size() < static_cast<std::size_t>(std::max(max_scans, 0)); ++k) {
        idx.push_back(k);
      }
      break;
    }
  }
  return idx;
}

RadarFeatures buildFeatures(const std::vector<FeatureScan>& scans, const Eigen::Matrix4d& world_from_ref,
                            std::int64_t ref_us) {
  std::vector<RadarScan> rs;
  rs.reserve(scans.size());
  for (const auto& s : scans) rs.push_back({s.xyz, s.vx_comp, s.vy_comp, s.timestamp_us, s.ego_from_radar, s.world_from_ego});
  const AccumulatedCloud cloud = accumulate(rs, world_from_ref, ref_us, AccumMode::kEgoVelocity);

  RadarFeatures out(cloud.xyz.rows(), 8);
  const Eigen::Matrix4d ref_from_world = world_from_ref.inverse();
  Eigen::Index row = 0;
  for (const auto& s : scans) {
    const Eigen::Matrix3d rot = (ref_from_world * s.world_from_ego * s.ego_from_radar).topLeftCorner<3, 3>();
    for (Eigen::Index i = 0; i < s.xyz.rows(); ++i, ++row) {
      const Eigen::Vector3d v = rot * Eigen::Vector3d(s.vx_comp(i), s.vy_comp(i), 0.0);
      out(row, 0) = cloud.xyz(row, 0);
      out(row, 1) = cloud.xyz(row, 1);
      out(row, 2) = cloud.xyz(row, 2);
      out(row, 3) = s.rcs.size() ? s.rcs(i) : 0.0;
      out(row, 4) = v.x();
      out(row, 5) = v.y();
      out(row, 6) = cloud.age_s(row);
      out(row, 7) = s.dyn_prop.size() ? s.dyn_prop(i) : 0.0;
    }
  }
  return out;
}

}  // namespace rcf::radar
