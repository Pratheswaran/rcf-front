// Golden-output equivalence for the radar health checks (REQ_SYS_007/008): the C++ port must reproduce the
// Python reference (states exactly, angles within 1e-12). Golden file: tools/golden/make_radar_health_golden.py.
#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "rcf_ego_motion/radar_health.hpp"

namespace {

double num(const std::string& s) { return s == "nan" ? std::numeric_limits<double>::quiet_NaN() : std::stod(s); }

std::vector<std::string> split(const std::string& line) {
  std::istringstream ss(line);
  std::vector<std::string> out;
  for (std::string w; ss >> w;) out.push_back(w);
  return out;
}

bool same(double a, double b, double tol) { return (std::isnan(a) && std::isnan(b)) || std::abs(a - b) <= tol; }

struct Counts {
  int cons_steps = 0, mis_steps = 0, geo = 0;
};

Counts check(const std::string& path) {
  std::ifstream in(path);
  EXPECT_TRUE(in.good()) << "cannot open " << path;
  std::string line;
  std::getline(in, line);
  EXPECT_EQ(line, "rcf_golden radar_health 1");
  Counts c;
  while (std::getline(in, line)) {
    const auto h = split(line);
    if (h.empty()) continue;
    if (h[0] == "cons") {
      rcf::ego::ConsistencyMonitor mon;
      const int n = std::stoi(h[2]);
      for (int i = 0; i < n; ++i) {
        std::getline(in, line);
        const auto v = split(line);
        const auto s = mon.update(num(v[0]), num(v[1]), num(v[2]));
        EXPECT_EQ(static_cast<int>(s), std::stoi(v[3])) << h[1] << " step " << i;
        ++c.cons_steps;
      }
    } else if (h[0] == "mis") {
      rcf::ego::MisalignmentEstimator est;
      const int n = std::stoi(h[2]);
      for (int i = 0; i < n; ++i) {
        std::getline(in, line);
        const auto v = split(line);
        const bool used = est.update(num(v[0]), num(v[1]), num(v[2]));
        EXPECT_EQ(used ? 1 : 0, std::stoi(v[3])) << h[1] << " step " << i;
        EXPECT_TRUE(same(est.estimate(), num(v[4]), 1e-12)) << h[1] << " step " << i << ": " << est.estimate();
        ++c.mis_steps;
      }
    } else if (h[0] == "geo") {
      const int n = std::stoi(h[1]);
      for (int i = 0; i < n; ++i) {
        std::getline(in, line);
        const auto v = split(line);
        Eigen::Matrix2d r;
        r << num(v[4]), num(v[5]), num(v[6]), num(v[7]);
        const Eigen::Vector2d e =
            rcf::ego::expectedSensorVelocity(num(v[0]), num(v[1]), Eigen::Vector2d(num(v[2]), num(v[3])), r);
        EXPECT_NEAR(e.x(), num(v[10]), 1e-12) << "geo " << i;
        EXPECT_NEAR(e.y(), num(v[11]), 1e-12) << "geo " << i;
        EXPECT_NEAR(rcf::ego::scanAngle(e, Eigen::Vector2d(num(v[8]), num(v[9]))), num(v[12]), 1e-12) << "geo " << i;
        ++c.geo;
      }
    }
  }
  return c;
}

}  // namespace

TEST(RadarHealth, MatchesPythonSynthetic) {
  const Counts c = check(std::string(GOLDEN_DIR) + "/radar_health_synthetic.txt");
  EXPECT_EQ(c.cons_steps, 2400);
  EXPECT_EQ(c.mis_steps, 1200);
  EXPECT_EQ(c.geo, 200);
}

TEST(RadarHealth, SlipLongerThanOneSecondIsFlaggedShorterIsNot) {
  rcf::ego::ConsistencyMonitor mon;
  double t = 0.0;
  for (; t < 5.0; t += 0.075) EXPECT_EQ(mon.update(t, 10.0, 10.0), rcf::ego::Consistency::OK);
  for (; t < 5.6; t += 0.075) EXPECT_NE(mon.update(t, 12.0, 10.0), rcf::ego::Consistency::INCONSISTENT);
  for (; t < 8.0; t += 0.075) mon.update(t, 10.0, 10.0);
  EXPECT_EQ(mon.state(), rcf::ego::Consistency::OK);
  rcf::ego::Consistency s = rcf::ego::Consistency::OK;
  for (; t < 9.5; t += 0.075) s = mon.update(t, 12.0, 10.0);
  EXPECT_EQ(s, rcf::ego::Consistency::INCONSISTENT);
}

TEST(RadarHealth, WeightedMedianPrefersFastScans) {
  EXPECT_DOUBLE_EQ(rcf::ego::weightedMedian({0.0, 1.0, 2.0}, {1.0, 1.0, 10.0}), 2.0);
  EXPECT_DOUBLE_EQ(rcf::ego::weightedMedian({3.0, 1.0, 2.0}, {1.0, 1.0, 1.0}), 2.0);
  EXPECT_TRUE(std::isnan(rcf::ego::weightedMedian({}, {})));
}
