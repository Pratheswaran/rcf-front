// Golden-output equivalence of radar_features (causal scan selection + the training feature recipe) with
// perception/rcf/data/radar_features.py (tolerance 1e-4), plus behaviour tests.
#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "rcf_radar_preproc/radar_features.hpp"

using rcf::radar::FeatureScan;
using rcf::radar::RadarFeatures;

namespace {

Eigen::Matrix4d readMat(std::istream& ss) {
  Eigen::Matrix4d m;
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) ss >> m(r, c);
  return m;
}

struct Case {
  std::string name;
  int max_scans = 5;
  std::int64_t ref_us = 0;
  Eigen::Matrix4d world_from_ref;
  std::vector<FeatureScan> scans;
  std::size_t n_selected = 0;
  std::vector<std::vector<double>> expect;
};

std::vector<Case> load(const std::string& path) {
  std::ifstream in(path);
  if (!in) return {};
  std::string line, tag;
  std::getline(in, line);
  if (line.rfind("rcf_golden radar_features 1", 0) != 0) throw std::runtime_error("bad header " + path);
  std::vector<Case> cases;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    std::istringstream ss(line);
    Case c;
    std::size_t n_scans = 0;
    ss >> tag >> c.name >> n_scans >> c.max_scans >> c.ref_us;
    if (tag != "case") throw std::runtime_error("expected case: " + line);
    c.world_from_ref = readMat(ss);
    for (std::size_t k = 0; k < n_scans; ++k) {
      std::getline(in, line);
      std::istringstream sl(line);
      FeatureScan s;
      Eigen::Index n = 0;
      sl >> tag >> n >> s.timestamp_us;
      s.ego_from_radar = readMat(sl);
      s.world_from_ego = readMat(sl);
      s.xyz.resize(n, 3);
      s.rcs.resize(n); s.vx_comp.resize(n); s.vy_comp.resize(n); s.dyn_prop.resize(n);
      for (Eigen::Index i = 0; i < n; ++i) {
        in >> s.xyz(i, 0) >> s.xyz(i, 1) >> s.xyz(i, 2) >> s.rcs(i) >> s.vx_comp(i) >> s.vy_comp(i) >> s.dyn_prop(i);
      }
      if (n > 0) std::getline(in, line);   // rest of the last point line
      c.scans.push_back(std::move(s));
    }
    std::getline(in, line);
    std::istringstream el(line);
    std::size_t n_out = 0;
    el >> tag >> c.n_selected >> n_out;
    if (tag != "expect") throw std::runtime_error("expected expect in " + c.name + ": " + line);
    for (std::size_t i = 0; i < n_out; ++i) {
      std::vector<double> r(8);
      for (auto& v : r) in >> v;
      c.expect.push_back(r);
    }
    if (n_out > 0) std::getline(in, line);
    cases.push_back(std::move(c));
  }
  return cases;
}

void checkFile(const std::string& path, bool required) {
  const auto cases = load(path);
  if (cases.empty()) {
    if (required) FAIL() << "missing golden file " << path;
    std::cout << "[  SKIPPED ] " << path << " not present (local-only file)\n";
    return;
  }
  double worst = 0.0;
  std::size_t points = 0;
  for (const auto& c : cases) {
    std::vector<std::int64_t> ts;
    for (const auto& s : c.scans) ts.push_back(s.timestamp_us);
    const auto sel = rcf::radar::selectCausal(ts, c.ref_us, c.max_scans);
    ASSERT_EQ(sel.size(), c.n_selected) << c.name;
    std::vector<FeatureScan> chosen;
    for (auto i : sel) chosen.push_back(c.scans[i]);
    const RadarFeatures f = rcf::radar::buildFeatures(chosen, c.world_from_ref, c.ref_us);
    ASSERT_EQ(static_cast<std::size_t>(f.rows()), c.expect.size()) << c.name;
    for (Eigen::Index i = 0; i < f.rows(); ++i) {
      for (int j = 0; j < 8; ++j) {
        const double tol = 1e-4 * std::max(1.0, std::fabs(c.expect[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]));
        const double d = std::fabs(f(i, j) - c.expect[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]);
        worst = std::max(worst, d);
        EXPECT_LE(d, tol) << c.name << " point " << i << " column " << j;
      }
    }
    points += c.expect.size();
  }
  std::cout << "[ golden   ] " << path << ": " << cases.size() << " cases, " << points << " points, worst diff "
            << worst << "\n";
}

}  // namespace

TEST(RadarFeatures, MatchesPythonSynthetic) { checkFile(std::string(GOLDEN_DIR) + "/radar_features_synthetic.txt", true); }

TEST(RadarFeatures, MatchesPythonNuScenes) { checkFile(std::string(GOLDEN_DIR) + "/radar_features_nuscenes.txt", false); }

TEST(RadarFeatures, CausalSelectionSkipsScansAfterReference) {
  const std::vector<std::int64_t> ts = {1000, 900, 800, 700, 600, 500, 400};
  const auto s = rcf::radar::selectCausal(ts, 950, 5);   // the scan at 1000 is after the image
  ASSERT_EQ(s.size(), 5u);
  EXPECT_EQ(s.front(), 1u);
  EXPECT_EQ(s.back(), 5u);
  EXPECT_TRUE(rcf::radar::selectCausal(ts, 300, 5).empty());
  EXPECT_EQ(rcf::radar::selectCausal(ts, 1000, 5).front(), 0u);   // equal time is usable
}

TEST(RadarFeatures, VelocityRotatedIntoReferenceFrame) {
  // Car turned 90 degrees left between the scan and the reference: a forward velocity at scan time
  // points to the right (-y) in the reference frame.
  FeatureScan s;
  s.timestamp_us = 0;
  s.xyz = Eigen::MatrixX3d::Zero(1, 3);
  s.rcs = Eigen::VectorXd::Constant(1, 5.0);
  s.vx_comp = Eigen::VectorXd::Constant(1, 2.0);
  s.vy_comp = Eigen::VectorXd::Zero(1);
  s.dyn_prop = Eigen::VectorXd::Constant(1, 3.0);
  Eigen::Matrix4d ref = Eigen::Matrix4d::Identity();
  ref.topLeftCorner<2, 2>() << 0, -1, 1, 0;   // yaw +90 deg
  const RadarFeatures f = rcf::radar::buildFeatures({s}, ref, 0);
  EXPECT_NEAR(f(0, 4), 0.0, 1e-12);
  EXPECT_NEAR(f(0, 5), -2.0, 1e-12);
  EXPECT_EQ(f(0, 3), 5.0);
  EXPECT_EQ(f(0, 7), 3.0);
}
