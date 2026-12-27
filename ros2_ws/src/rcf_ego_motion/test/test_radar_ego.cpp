// Golden-output equivalence: the C++ port must reproduce the Python reference (tolerance 1e-4).
#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>

#include "rcf_ego_motion/radar_ego.hpp"

using rcf::ego::IndexPairs;

namespace {

constexpr double kTol = 1e-4;

struct GoldenScan {
  std::string name;
  Eigen::VectorXd x, y, vx, vy;
  IndexPairs pairs;
  double sign = 1, yaw = 0;
  Eigen::Vector2d mount;
  Eigen::Matrix2d r2;
  bool valid = false;
  Eigen::Vector2d v_s, v_ego;
  int n_inliers = 0;
  std::vector<bool> mask;
  std::vector<double> comp;
};

struct Golden {
  rcf::ego::RansacParams params;
  std::vector<GoldenScan> scans;
};

Golden loadGolden(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open golden file " + path);
  Golden g;
  std::string line, tag;
  std::getline(in, line);
  if (line.rfind("rcf_golden radar_ego 1", 0) != 0) throw std::runtime_error("bad golden header: " + line);
  while (std::getline(in, line)) {
    std::istringstream ss(line);
    ss >> tag;
    if (tag == "params") {
      ss >> g.params.threshold >> g.params.iterations >> g.params.min_inliers >> g.params.min_inlier_ratio;
    } else if (tag == "scan") {
      GoldenScan s;
      int n = 0, np = 0;
      ss >> s.name >> n >> np >> s.sign >> s.yaw >> s.mount(0) >> s.mount(1) >> s.r2(0, 0) >> s.r2(0, 1) >>
          s.r2(1, 0) >> s.r2(1, 1);
      s.x.resize(n); s.y.resize(n); s.vx.resize(n); s.vy.resize(n);
      for (int i = 0; i < n; ++i) in >> s.x(i) >> s.y(i) >> s.vx(i) >> s.vy(i);
      for (int k = 0; k < np; ++k) {
        int a = 0, b = 0;
        in >> a >> b;
        s.pairs.emplace_back(a, b);
      }
      in >> tag >> s.valid >> s.v_s(0) >> s.v_s(1) >> s.v_ego(0) >> s.v_ego(1) >> s.n_inliers;
      in >> tag;  // "mask"
      for (int i = 0; i < n; ++i) { int b = 0; in >> b; s.mask.push_back(b != 0); }
      if (!in) throw std::runtime_error("golden file parse error in scan " + s.name +
                                        " (non-numeric value such as nan, or wrong counts)");
      std::getline(in, line);  // rest of mask line
      std::getline(in, line);  // "comp ..." (may be empty for invalid fits)
      std::istringstream cs(line);
      cs >> tag;
      double c = 0;
      while (cs >> c) s.comp.push_back(c);
      if (s.valid && s.comp.size() != s.mask.size())
        throw std::runtime_error("golden file: comp line of scan " + s.name + " has the wrong length");
      g.scans.push_back(std::move(s));
    }
  }
  return g;
}

// Committed synthetic file (always) + real nuScenes file (local only: dataset licence, git-ignored)
const Golden& golden() {
  static const Golden g = [] {
    Golden all = loadGolden(std::string(GOLDEN_DIR) + "/radar_ego_synthetic.txt");
    std::ifstream real(std::string(GOLDEN_DIR) + "/radar_ego_nuscenes.txt");
    if (real) {
      Golden r = loadGolden(std::string(GOLDEN_DIR) + "/radar_ego_nuscenes.txt");
      all.scans.insert(all.scans.end(), r.scans.begin(), r.scans.end());
      std::cout << "golden: synthetic + nuScenes scans (" << all.scans.size() << ")\n";
    } else {
      std::cout << "golden: synthetic scans only (" << all.scans.size() << "); nuScenes file not present\n";
    }
    return all;
  }();
  return g;
}

}  // namespace

TEST(RadarEgoGolden, FileLoadsAndHasScans) {
  EXPECT_GE(golden().scans.size(), 3u);
}

TEST(RadarEgoGolden, MatchesPythonReference) {
  int valid = 0;
  for (const auto& s : golden().scans) {
    SCOPED_TRACE(s.name);
    auto g = rcf::ego::radialGeometry(s.x, s.y, s.vx, s.vy);
    g.vr *= s.sign;
    const auto r = rcf::ego::ransacSensorVelocity(g.u, g.vr, golden().params, s.pairs);
    ASSERT_EQ(r.valid, s.valid);
    EXPECT_EQ(r.n_inliers(), s.n_inliers);
    EXPECT_EQ(r.inliers, s.mask);
    if (!s.valid) continue;
    ++valid;
    EXPECT_NEAR(r.v_s(0), s.v_s(0), kTol);
    EXPECT_NEAR(r.v_s(1), s.v_s(1), kTol);
    const Eigen::Vector2d v_ego = rcf::ego::sensorToEgoVelocity(s.r2 * r.v_s, s.mount, s.yaw);
    EXPECT_NEAR(v_ego(0), s.v_ego(0), kTol);
    EXPECT_NEAR(v_ego(1), s.v_ego(1), kTol);
    const Eigen::VectorXd comp = rcf::ego::compensateRadial(g.u, g.vr, r.v_s);
    ASSERT_EQ(static_cast<std::size_t>(comp.size()), s.comp.size());
    for (Eigen::Index i = 0; i < comp.size(); ++i) EXPECT_NEAR(comp(i), s.comp[static_cast<std::size_t>(i)], kTol);
  }
  EXPECT_GT(valid, 0);
}

TEST(RadarEgo, RecoversKnownVelocityWithRandomSampling) {
  // 40 stationary targets seen from a sensor moving at (12, 0.8) m/s, plus 10 moving targets.
  const int n = 50;
  Eigen::VectorXd x(n), y(n), vx(n), vy(n);
  std::mt19937 gen(7);
  std::uniform_real_distribution<double> ux(5, 45), uy(-12, 12), uv(-8, 8);
  const Eigen::Vector2d v_true(12.0, 0.8);
  for (int i = 0; i < n; ++i) {
    x(i) = ux(gen);
    y(i) = uy(gen);
    const double r = std::hypot(x(i), y(i));
    const Eigen::Vector2d u(x(i) / r, y(i) / r);
    const double vr = -u.dot(v_true) + (i >= 40 ? uv(gen) + 3.0 : 0.0);
    vx(i) = vr * u(0);
    vy(i) = vr * u(1);
  }
  const auto g = rcf::ego::radialGeometry(x, y, vx, vy);
  const auto r = rcf::ego::ransacSensorVelocity(g.u, g.vr);
  ASSERT_TRUE(r.valid);
  EXPECT_NEAR(r.v_s(0), 12.0, 1e-6);
  EXPECT_NEAR(r.v_s(1), 0.8, 1e-6);
  EXPECT_GE(r.n_inliers(), 40);
}

TEST(RadarEgo, LeverArmInATurn) {
  // Sensor 3.4 m ahead of the origin, yaw rate 0.3 rad/s: sensor moves 1.02 m/s more to the left.
  const Eigen::Vector2d v = rcf::ego::sensorToEgoVelocity({10.0, 1.02}, {3.4, 0.0}, 0.3);
  EXPECT_NEAR(v(0), 10.0, 1e-12);
  EXPECT_NEAR(v(1), 0.0, 1e-12);
}

TEST(RadarEgo, TooFewPointsIsInvalid) {
  Eigen::MatrixX2d u(3, 2);
  u << 1, 0, 0.8, 0.6, 0.8, -0.6;
  const auto r = rcf::ego::ransacSensorVelocity(u, Eigen::Vector3d(-10, -8, -8));
  EXPECT_FALSE(r.valid);
  EXPECT_EQ(r.n_inliers(), 0);
}
