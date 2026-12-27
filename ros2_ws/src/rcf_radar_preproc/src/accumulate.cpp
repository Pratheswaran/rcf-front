#include "rcf_radar_preproc/accumulate.hpp"

namespace rcf::radar {

AccumulatedCloud accumulate(const std::vector<RadarScan>& scans, const Eigen::Matrix4d& world_from_ego_cam,
                            std::int64_t cam_timestamp_us, AccumMode mode) {
  Eigen::Index total = 0;
  for (const auto& s : scans) total += s.xyz.rows();
  AccumulatedCloud out{Eigen::MatrixX3d(total, 3), Eigen::VectorXd(total)};
  if (scans.empty()) return out;

  const Eigen::Matrix4d ego_cam_from_world = world_from_ego_cam.inverse();
  Eigen::Index row = 0;
  for (const auto& s : scans) {
    const double age = static_cast<double>(cam_timestamp_us - s.timestamp_us) * 1e-6;
    const Eigen::Matrix4d t = (mode == AccumMode::kNone)
                                  ? scans.front().ego_from_radar  // pretend every scan was taken now
                                  : Eigen::Matrix4d(ego_cam_from_world * s.world_from_ego * s.ego_from_radar);
    const Eigen::Matrix3d rot = t.topLeftCorner<3, 3>();
    const Eigen::Vector3d trans = t.topRightCorner<3, 1>();
    for (Eigen::Index i = 0; i < s.xyz.rows(); ++i) {
      Eigen::Vector3d p = rot * s.xyz.row(i).transpose() + trans;
      if (mode == AccumMode::kEgoVelocity) {
        p += rot * Eigen::Vector3d(s.vx_comp(i), s.vy_comp(i), 0.0) * age;  // velocity into the target frame
      }
      out.xyz.row(row) = p.transpose();
      out.age_s(row) = age;
      ++row;
    }
  }
  return out;
}

}  // namespace rcf::radar
