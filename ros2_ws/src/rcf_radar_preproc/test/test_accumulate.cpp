// Golden-output equivalence for multi-scan radar accumulation (C++ vs Python reference, 1e-4).
#include <gtest/gtest.h>

#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "rcf_radar_preproc/accumulate.hpp"

using rcf::radar::AccumMode;
using rcf::radar::RadarScan;

namespace {

constexpr double kTol = 1e-4;

Eigen::Matrix4d readMat(std::istream& in) {
  Eigen::Matrix4d m;
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) in >> m(r, c);
  return m;
}

struct Case {
  std::string name;
  std::int64_t cam_ts = 0;
  Eigen::Matrix4d world_from_ego_cam;
  std::vector<RadarScan> scans;
  std::vector<std::pair<AccumMode, Eigen::MatrixX4d>> expected;  // x y z age
};

std::vector<Case> load(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::string line, tag;
  std::getline(in, line);
  if (line.rfind("rcf_golden radar_accum 1", 0) != 0) throw std::runtime_error("bad header in " + path);
  std::vector<Case> cases;
  while (in >> tag) {
    if (tag == "case") {
      Case c;
      int n_scans = 0, n_modes = 0;
      in >> c.name >> n_scans >> n_modes >> c.cam_ts;
      c.world_from_ego_cam = readMat(in);
      for (int k = 0; k < n_scans; ++k) {
        RadarScan s;
        int n = 0;
        in >> tag >> n >> s.timestamp_us;
        s.ego_from_radar = readMat(in);
        s.world_from_ego = readMat(in);
        s.xyz.resize(n, 3);
        s.vx_comp.resize(n);
        s.vy_comp.resize(n);
        for (int i = 0; i < n; ++i) in >> s.xyz(i, 0) >> s.xyz(i, 1) >> s.xyz(i, 2) >> s.vx_comp(i) >> s.vy_comp(i);
        c.scans.push_back(std::move(s));
      }
      for (int m = 0; m < n_modes; ++m) {
        int mode = 0, n = 0;
        in >> tag >> mode >> n;
        Eigen::MatrixX4d e(n, 4);
        for (int i = 0; i < n; ++i) in >> e(i, 0) >> e(i, 1) >> e(i, 2) >> e(i, 3);
        c.expected.emplace_back(static_cast<AccumMode>(mode), e);
      }
      if (!in) throw std::runtime_error("parse error in case " + c.name + " of " + path);
      cases.push_back(std::move(c));
    } else {
      throw std::runtime_error("unknown tag " + tag + " in " + path);
    }
  }
  return cases;
}

void checkFile(const std::string& path, bool required) {
  if (!std::ifstream(path)) {
    if (required) FAIL() << "missing " << path;
    std::cout << "skipped (not present): " << path << "\n";
    return;
  }
  const auto cases = load(path);
  ASSERT_FALSE(cases.empty());
  double worst = 0.0;
  std::size_t points = 0;
  for (const auto& c : cases) {
    SCOPED_TRACE(c.name);
    for (const auto& [mode, e] : c.expected) {
      const auto out = rcf::radar::accumulate(c.scans, c.world_from_ego_cam, c.cam_ts, mode);
      ASSERT_EQ(out.xyz.rows(), e.rows());
      if (e.rows() == 0) continue;
      const double err = std::max((out.xyz - e.leftCols<3>()).cwiseAbs().maxCoeff(),
                                  (out.age_s - e.col(3)).cwiseAbs().maxCoeff());
      EXPECT_LT(err, kTol) << "mode " << static_cast<int>(mode);
      worst = std::max(worst, err);
      points += static_cast<std::size_t>(e.rows());
    }
  }
  std::cout << path.substr(path.find_last_of('/') + 1) << ": " << cases.size() << " cases, " << points
            << " points, max |C++ - Python| = " << worst << " m\n";
}

Eigen::Matrix4d planarPose(double x, double y, double yaw) {
  Eigen::Matrix4d t = Eigen::Matrix4d::Identity();
  t(0, 0) = std::cos(yaw); t(0, 1) = -std::sin(yaw);
  t(1, 0) = std::sin(yaw); t(1, 1) = std::cos(yaw);
  t(0, 3) = x; t(1, 3) = y;
  return t;
}

}  // namespace

TEST(AccumulateGolden, SyntheticMatchesPython) {
  checkFile(std::string(GOLDEN_DIR) + "/radar_accum_synthetic.txt", true);
}

TEST(AccumulateGolden, NuScenesMatchesPythonIfPresent) {
  checkFile(std::string(GOLDEN_DIR) + "/radar_accum_nuscenes.txt", false);
}

TEST(Accumulate, StaticPointStaysPutWhileEgoDrives) {
  // A static target 20 m ahead at t0; the car drives 1 m forward by camera time.
  RadarScan old;
  old.xyz = Eigen::MatrixX3d(1, 3);
  old.xyz << 20.0, 0.0, 0.0;
  old.vx_comp = Eigen::VectorXd::Zero(1);
  old.vy_comp = Eigen::VectorXd::Zero(1);
  old.timestamp_us = 0;
  old.world_from_ego = planarPose(100.0, 50.0, 0.0);
  const auto out = rcf::radar::accumulate({old}, planarPose(101.0, 50.0, 0.0), 100000, AccumMode::kEgo);
  EXPECT_NEAR(out.xyz(0, 0), 19.0, 1e-12);
  EXPECT_NEAR(out.age_s(0), 0.1, 1e-12);
}

TEST(Accumulate, MovingPointIsPropagatedByItsVelocity) {
  RadarScan old;
  old.xyz = Eigen::MatrixX3d(1, 3);
  old.xyz << 20.0, 0.0, 0.0;
  old.vx_comp = Eigen::VectorXd::Constant(1, 10.0);  // target driving away at 10 m/s
  old.vy_comp = Eigen::VectorXd::Zero(1);
  const auto out = rcf::radar::accumulate({old}, Eigen::Matrix4d::Identity(), 200000, AccumMode::kEgoVelocity);
  EXPECT_NEAR(out.xyz(0, 0), 22.0, 1e-12);
}

TEST(Accumulate, EmptyInput) {
  const auto out = rcf::radar::accumulate({}, Eigen::Matrix4d::Identity(), 0);
  EXPECT_EQ(out.xyz.rows(), 0);
}
