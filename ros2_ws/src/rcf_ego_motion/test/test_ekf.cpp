// Golden-output equivalence for the speed/yaw EKF: C++ must reproduce the Python reference (1e-4)
// at every processed event, including gating, NaN skipping and the wait for the first wheel speed.
#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "rcf_ego_motion/ekf.hpp"

using rcf::ego::EkfNoise;
using rcf::ego::EkfOutput;
using rcf::ego::EkfUse;
using rcf::ego::MeasEvent;
using rcf::ego::MeasKind;

namespace {

constexpr double kTol = 1e-4;

struct Sequence {
  std::string name;
  EkfUse use;
  std::vector<MeasEvent> events;
  std::vector<EkfOutput> expected;
};

double num(std::istream& in) {  // accepts "nan"
  std::string tok;
  in >> tok;
  if (!in) throw std::runtime_error("golden ekf file: unexpected end of data");
  return std::stod(tok);
}

std::vector<Sequence> load(const std::string& path, EkfNoise& noise) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::string line, tag;
  std::getline(in, line);
  if (line.rfind("rcf_golden ekf 1", 0) != 0) throw std::runtime_error("bad header in " + path);
  std::vector<Sequence> seqs;
  while (in >> tag) {
    if (tag == "noise") {
      noise.accel_jerk = num(in); noise.yaw_acc = num(in); noise.bias_walk = num(in);
      noise.wheel = num(in); noise.imu = num(in); noise.bicycle = num(in); noise.gate = num(in);
    } else if (tag == "sequence") {
      Sequence s;
      int uw = 0, ui = 0, ub = 0;
      std::size_t ne = 0, no = 0;
      in >> s.name >> uw >> ui >> ub >> ne >> no;
      s.use = {uw != 0, ui != 0, ub != 0};
      for (std::size_t i = 0; i < ne; ++i) {
        const double t = num(in);
        const int k = static_cast<int>(num(in));
        s.events.push_back({t, static_cast<MeasKind>(k), num(in)});
      }
      for (std::size_t i = 0; i < no; ++i) {
        EkfOutput o{};
        o.t = num(in);
        for (int j = 0; j < 4; ++j) o.x(j) = num(in);
        for (int j = 0; j < 4; ++j) o.std(j) = num(in);
        s.expected.push_back(o);
      }
      seqs.push_back(std::move(s));
    } else {
      throw std::runtime_error("golden ekf file: unknown tag " + tag);
    }
  }
  return seqs;
}

void checkFile(const std::string& path, bool required) {
  std::ifstream probe(path);
  if (!probe) {
    if (required) FAIL() << "missing " << path;
    std::cout << "skipped (not present): " << path << "\n";
    return;
  }
  EkfNoise noise;
  const auto seqs = load(path, noise);
  ASSERT_FALSE(seqs.empty());
  for (const auto& s : seqs) {
    SCOPED_TRACE(s.name);
    const auto out = rcf::ego::runEkf(s.events, noise, s.use);
    ASSERT_EQ(out.size(), s.expected.size());
    double max_err = 0.0;
    for (std::size_t i = 0; i < out.size(); ++i) {
      ASSERT_NEAR(out[i].t, s.expected[i].t, 1e-9) << "event " << i;
      max_err = std::max({max_err, (out[i].x - s.expected[i].x).cwiseAbs().maxCoeff(),
                          (out[i].std - s.expected[i].std).cwiseAbs().maxCoeff()});
    }
    EXPECT_LT(max_err, kTol);
    std::cout << s.name << ": " << out.size() << " steps, max |C++ - Python| = " << max_err << "\n";
  }
}

}  // namespace

TEST(EkfGolden, SyntheticMatchesPython) { checkFile(std::string(GOLDEN_DIR) + "/ekf_synthetic.txt", true); }

TEST(EkfGolden, NuScenesMatchesPythonIfPresent) {
  checkFile(std::string(GOLDEN_DIR) + "/ekf_nuscenes.txt", false);
}

TEST(Ekf, WaitsForFirstWheelSpeed) {
  const std::vector<MeasEvent> ev = {{0.0, MeasKind::kImu, 0.1}, {0.01, MeasKind::kWheel, 12.0},
                                     {0.02, MeasKind::kWheel, 12.0}};
  const auto out = rcf::ego::runEkf(ev);
  ASSERT_EQ(out.size(), 2u);
  EXPECT_NEAR(out[0].x(0), 12.0, 1e-12);
}

TEST(Ekf, GatesOutWheelSpike) {
  std::vector<MeasEvent> ev;
  for (int i = 0; i < 200; ++i) ev.push_back({0.01 * i, MeasKind::kWheel, 10.0});
  ev.push_back({2.0, MeasKind::kWheel, 15.0});  // 5 m/s spike
  const auto out = rcf::ego::runEkf(ev);
  EXPECT_NEAR(out.back().x(0), 10.0, 0.05);
}

TEST(Ekf, CovarianceStaysSymmetricPositive) {
  rcf::ego::SpeedYawEkf ekf;
  for (int i = 0; i < 1000; ++i) {
    ekf.predict(0.01);
    ekf.updateWheel(10.0);
    ekf.updateImu(0.05);
    ekf.updateBicycle(0.005);
  }
  const Eigen::Matrix4d p = ekf.covariance();
  EXPECT_LT((p - p.transpose()).cwiseAbs().maxCoeff(), 1e-12);
  EXPECT_GT(Eigen::SelfAdjointEigenSolver<Eigen::Matrix4d>(p).eigenvalues().minCoeff(), 0.0);
}
