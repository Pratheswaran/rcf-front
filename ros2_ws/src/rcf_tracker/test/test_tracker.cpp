// Golden-output equivalence of the C++ tracker with perception/rcf/track (IDs and counters exact, filter
// states within 1e-6), plus behaviour tests of the assignment and time-to-collision.
#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "rcf_tracker/frames.hpp"
#include "rcf_tracker/hungarian.hpp"
#include "rcf_tracker/tracker.hpp"

using rcf::track::Det;
using rcf::track::Tracker;

namespace {

struct ExpTrack {
  unsigned id = 0;
  int cls = 0, confirmed = 0, hits = 0, misses = 0, age = 0, cv = 0;
  double logit = 0, t = 0;
  std::vector<double> x, P;
};

void checkFile(const std::string& path, bool required) {
  std::ifstream in(path);
  if (!in) {
    if (required) FAIL() << "missing " << path;
    std::cout << "[  SKIPPED ] " << path << " not present (local-only file)\n";
    return;
  }
  std::string line, tag, name;
  std::getline(in, line);
  ASSERT_EQ(line.rfind("rcf_golden tracker 1", 0), 0u);
  int sequences = 0;
  long states = 0;
  double worst_x = 0, worst_p = 0;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    std::istringstream ss(line);
    int n_frames = 0;
    ss >> tag >> name >> n_frames;
    ASSERT_EQ(tag, "sequence");
    Tracker trk;
    for (int f = 0; f < n_frames; ++f) {
      std::getline(in, line);
      std::istringstream fl(line);
      double t = 0;
      int nd = 0;
      fl >> tag >> t >> nd;
      ASSERT_EQ(tag, "frame");
      std::vector<Det> dets(static_cast<size_t>(nd));
      for (auto& d : dets) {
        std::getline(in, line);
        std::istringstream dl(line);
        dl >> d.x >> d.y >> d.vx >> d.vy >> d.cls >> d.score >> d.pos_var >> d.vel_var >> d.length >> d.width >>
            d.height >> d.yaw;
      }
      const auto& tracks = trk.step(t, dets);
      std::getline(in, line);
      std::istringstream tl(line);
      size_t nt = 0;
      tl >> tag >> nt;
      ASSERT_EQ(tag, "tracks");
      ASSERT_EQ(tracks.size(), nt) << name << " frame " << f;
      for (size_t k = 0; k < nt; ++k) {
        std::getline(in, line);
        std::istringstream el(line);
        ExpTrack e;
        el >> e.id >> e.cls >> e.confirmed >> e.hits >> e.misses >> e.age >> e.cv >> e.logit >> e.t;
        const size_t n = e.cv ? 4 : 5;
        e.x.resize(n);
        e.P.resize(n * n);
        for (auto& v : e.x) el >> v;
        for (auto& v : e.P) el >> v;
        const auto& tr = tracks[k];
        ASSERT_EQ(tr.id, e.id) << name << " frame " << f << " track " << k;
        ASSERT_EQ(tr.cls, e.cls);
        ASSERT_EQ(static_cast<int>(tr.confirmed), e.confirmed) << name << " id " << e.id;
        ASSERT_EQ(tr.hits, e.hits);
        ASSERT_EQ(tr.misses, e.misses);
        ASSERT_EQ(tr.age, e.age);
        ASSERT_EQ(static_cast<int>(tr.cv), e.cv);
        EXPECT_NEAR(tr.logit, e.logit, 1e-9);
        for (size_t i = 0; i < n; ++i) {
          const double d = std::fabs(tr.kf->x(static_cast<Eigen::Index>(i)) - e.x[i]);
          worst_x = std::max(worst_x, d);
          EXPECT_LE(d, 1e-6 * std::max(1.0, std::fabs(e.x[i]))) << name << " frame " << f << " id " << e.id << " x" << i;
        }
        for (size_t i = 0; i < n * n; ++i) {
          const double d = std::fabs(tr.kf->P(static_cast<Eigen::Index>(i / n), static_cast<Eigen::Index>(i % n)) - e.P[i]);
          worst_p = std::max(worst_p, d);
          EXPECT_LE(d, 1e-6 * std::max(1.0, std::fabs(e.P[i]))) << name << " frame " << f << " id " << e.id << " P" << i;
        }
        ++states;
      }
    }
    ++sequences;
  }
  std::cout << "[ golden   ] " << path << ": " << sequences << " sequences, " << states
            << " track states, worst state diff " << worst_x << ", worst covariance diff " << worst_p << "\n";
}

}  // namespace

TEST(Tracker, MatchesPythonSynthetic) { checkFile(std::string(GOLDEN_DIR) + "/tracker_synthetic.txt", true); }

TEST(Tracker, MatchesPythonNuScenes) { checkFile(std::string(GOLDEN_DIR) + "/tracker_nuscenes.txt", false); }

TEST(Tracker, AssignmentIsOptimalOnRectangularMatrices) {
  Eigen::MatrixXd c(2, 3);
  c << 4, 1, 3, 2, 0, 5;   // two optimal assignments, both with cost 3: (0,2)+(1,1) and (0,1)+(1,0)
  const auto a = rcf::track::linearSumAssignment(c);
  ASSERT_EQ(a.size(), 2u);
  double sum = 0;
  for (auto [i, j] : a) sum += c(i, j);
  EXPECT_DOUBLE_EQ(sum, 3.0);
  Eigen::MatrixXd d(3, 1);
  d << 5, 2, 7;
  const auto b = rcf::track::linearSumAssignment(d);
  ASSERT_EQ(b.size(), 1u);
  EXPECT_EQ(b[0].first, 1);
}

TEST(Tracker, TimeToCollision) {
  EXPECT_DOUBLE_EQ(rcf::track::timeToCollision(23.4, 0.0, -10.0, 4.0, 1.8), (23.4 - 2.0 - 3.4) / 10.0);
  EXPECT_TRUE(std::isinf(rcf::track::timeToCollision(23.4, 0.0, 2.0, 4.0, 1.8)));
  EXPECT_TRUE(std::isinf(rcf::track::timeToCollision(23.4, 5.0, -10.0, 4.0, 1.8)));
}

// base_link <-> world round trip and time-to-collision in the ego frame (tracker_node output).
TEST(Tracker, FramesAndTimeToCollision) {
  using rcf::track::EgoPose;
  const EgoPose pose{12.0, -3.0, 0.7};
  // stationary car 20 m ahead in base_link, ego at 10 m/s straight
  Det d{20.0, 0.0, 0.0, 0.0, 0, 0.9, 0.04, 0.25};
  const Det w = rcf::track::detToWorld(d, pose);
  rcf::track::Track tr(w, 0.0, 7);
  const auto o = rcf::track::trackToBase(tr, pose, 10.0, 0.0);
  EXPECT_NEAR(o.x, 20.0, 1e-12);
  EXPECT_NEAR(o.y, 0.0, 1e-12);
  EXPECT_NEAR(o.yaw, 0.0, 1e-12);
  EXPECT_NEAR(o.pos_cov(0, 0), 0.04, 1e-12);          // isotropic: rotation leaves it unchanged
  EXPECT_NEAR(o.ttc, (20.0 - 0.5 * 4.5 - 3.4) / 10.0, 1e-12);
  EXPECT_EQ(o.id, 7u);
  // object beside the corridor or moving away: no collision
  EXPECT_TRUE(std::isinf(rcf::track::trackToBase(rcf::track::Track(rcf::track::detToWorld(
      Det{20.0, 4.0, 0.0, 0.0, 0, 0.9, 0.04, 0.25}, pose), 0.0, 8), pose, 10.0, 0.0).ttc));
  EXPECT_TRUE(std::isinf(rcf::track::trackToBase(tr, pose, -1.0, 0.0).ttc));
  // turning ego: an object at y = 1 m gets an extra closing term omega * y
  const Det d2{20.0, 1.0, 0.0, 0.0, 0, 0.9, 0.04, 0.25};
  rcf::track::Track tr2(rcf::track::detToWorld(d2, pose), 0.0, 9);
  EXPECT_NEAR(rcf::track::trackToBase(tr2, pose, 10.0, -0.5).ttc, (20.0 - 0.5 * 4.5 - 3.4) / 10.5, 1e-12);
}
