// Golden-file equivalence of the C++ monitor core with the Python reference rcf.monitor
// (tools/golden/make_monitor_golden.py): synthetic patterns re-created here from the same integer formulas
// (committed, CI) and real validation images (nuScenes-derived, git-ignored, run when present).
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "rcf_safety_monitor/monitor.hpp"

using namespace rcf::monitor;

namespace {
constexpr int W = 800, H = 448;

std::vector<std::uint32_t> lcg(size_t n, std::uint64_t seed) {
  std::vector<std::uint32_t> out(n);
  std::uint64_t s = seed;
  for (size_t i = 0; i < n; ++i) {
    s = (s * 1103515245ULL + 12345ULL) & 0x7FFFFFFFULL;
    out[i] = static_cast<std::uint32_t>((s >> 16) & 255);
  }
  return out;
}

// Mirror of make_monitor_golden.pattern(): interleaved RGB
std::vector<std::uint8_t> makePattern(int pid) {
  std::vector<std::uint8_t> img(static_cast<size_t>(W) * H * 3);
  for (int c = 0; c < 3; ++c) {
    std::vector<std::uint32_t> noise, blk;
    if (pid == 2) noise = lcg(static_cast<size_t>(W) * H, 7 + static_cast<std::uint64_t>(c));
    if (pid == 6) blk = lcg(static_cast<size_t>(H / 40 + 1) * (W / 40 + 1), 13 + static_cast<std::uint64_t>(c));
    if (pid == 9) noise = lcg(static_cast<size_t>(W) * H, 23 + static_cast<std::uint64_t>(c));
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        long v = 0;
        const long chk = ((x / 16 + y / 16) % 2);
        switch (pid) {
          case 0: v = (static_cast<long>(x) * 255 / (W - 1) + 20 * c) % 256; break;
          case 1: v = chk * 200 + 20 + 10 * c; break;
          case 2: v = noise[static_cast<size_t>(y) * W + static_cast<size_t>(x)]; break;
          case 3: v = 0; break;
          case 4: v = 252; break;
          case 5: v = chk * 12; break;
          case 6: v = blk[static_cast<size_t>(y / 40) * (W / 40 + 1) + static_cast<size_t>(x / 40)]; break;
          case 7: v = chk * 155 + 100; break;
          case 8: v = x < 640 ? 128 : chk * 200 + 20; break;
          case 9: {   // many blocks exactly at the 20 / 250 limits (tie handling)
            const long n = noise[static_cast<size_t>(y) * W + static_cast<size_t>(x)];
            v = (n % 2 == 0) ? 20 : n % 40;
            if (y >= 200 && x >= 400) v = (n % 3 == 0) ? 250 : 245 + n % 11;
            break;
          }
          default: break;
        }
        img[(static_cast<size_t>(y) * W + static_cast<size_t>(x)) * 3 + static_cast<size_t>(c)] = static_cast<std::uint8_t>(v);
      }
    }
  }
  return img;
}

struct Golden {
  Thresholds thr;
  struct Case {
    std::string name, source;
    int radar_points;
    double m[6];
    int mode, cam_lost, rad_lost, reasons;
  };
  std::vector<Case> cases;
  struct Frame {
    int cam_lost, rad_lost, mode, active;
  };
  std::vector<Frame> sm;
};

bool load(const std::string& path, Golden& g) {
  std::ifstream f(path);
  if (!f) return false;
  std::string tag, ver;
  int n;
  f >> tag >> ver >> n;
  f >> tag >> g.thr.cam_lost_std >> g.thr.cam_featureless_frac >> g.thr.cam_tile_std >> g.thr.cam_dark_frac >>
      g.thr.cam_saturated_frac >> g.thr.cam_sharpness >> g.thr.radar_lost_points;
  for (int i = 0; i < n; ++i) {
    Golden::Case c;
    f >> tag >> c.name >> c.source >> c.radar_points;
    f >> tag;
    for (double& v : c.m) f >> v;
    f >> tag >> c.mode >> c.cam_lost >> c.rad_lost >> c.reasons;
    g.cases.push_back(c);
  }
  int frames = 0;
  if (f >> tag >> frames && tag == "sm") {
    for (int i = 0; i < frames; ++i) {
      Golden::Frame fr;
      f >> fr.cam_lost >> fr.rad_lost >> fr.mode >> fr.active;
      g.sm.push_back(fr);
    }
  }
  return true;
}

void checkCases(const Golden& g, const std::string& dir) {
  double worst_rel = 0.0;
  for (const auto& c : g.cases) {
    std::vector<std::uint8_t> img;
    if (c.source.rfind("pattern:", 0) == 0) {
      img = makePattern(std::stoi(c.source.substr(8)));
    } else {
      std::ifstream bin(dir + "/" + c.source.substr(5), std::ios::binary);
      ASSERT_TRUE(bin) << c.source;
      img.assign(std::istreambuf_iterator<char>(bin), {});
      ASSERT_EQ(img.size(), static_cast<size_t>(W) * H * 3) << c.source;
    }
    const Assessment a = assess(img.data(), W, H, c.radar_points, g.thr);
    const double got[6] = {a.camera.std, a.camera.mean, a.camera.dark_frac, a.camera.saturated_frac,
                           a.camera.featureless_frac, a.camera.sharpness};
    for (int k = 0; k < 6; ++k) {
      const double rel = std::fabs(got[k] - c.m[k]) / std::max(1.0, std::fabs(c.m[k]));
      worst_rel = std::max(worst_rel, rel);
      EXPECT_LT(rel, 1e-9) << c.name << " metric " << k << " got " << got[k] << " want " << c.m[k];
    }
    EXPECT_EQ(a.mode, c.mode) << c.name;
    EXPECT_EQ(a.camera_lost, c.cam_lost != 0) << c.name;
    EXPECT_EQ(a.radar_lost, c.rad_lost != 0) << c.name;
    EXPECT_EQ(a.reasons, c.reasons) << c.name;
  }
  std::printf("[ golden   ] %zu image cases, worst relative metric difference %.3g\n", g.cases.size(), worst_rel);
}
}  // namespace

TEST(Monitor, MatchesPythonSynthetic) {
  Golden g;
  ASSERT_TRUE(load(std::string(GOLDEN_DIR) + "/monitor_synthetic.txt", g));
  checkCases(g, GOLDEN_DIR);
  ModeStateMachine sm;
  int mism = 0;
  for (size_t i = 0; i < g.sm.size(); ++i) {
    const auto& fr = g.sm[i];
    const Mode got = sm.step(fr.cam_lost != 0, fr.rad_lost != 0, static_cast<Mode>(fr.mode));
    mism += got != fr.active;
    EXPECT_EQ(got, fr.active) << "state machine frame " << i;
  }
  std::printf("[ golden   ] state machine: %zu frames, %d mismatches\n", g.sm.size(), mism);
}

TEST(Monitor, MatchesPythonNuScenes) {
  Golden g;
  if (!load(std::string(GOLDEN_DIR) + "/monitor_nuscenes.txt", g)) GTEST_SKIP() << "no nuScenes golden file (git-ignored)";
  checkCases(g, GOLDEN_DIR);
}

TEST(Monitor, DebounceAndRecovery) {
  ModeStateMachine sm;   // enter after 2 lost frames, recover after 5 healthy frames
  EXPECT_EQ(sm.step(true, false, FALLBACK_RADAR), NOMINAL);           // 1 lost frame: not yet
  EXPECT_EQ(sm.step(true, false, FALLBACK_RADAR), FALLBACK_RADAR);    // 2: fallback
  for (int i = 0; i < 4; ++i) EXPECT_EQ(sm.step(false, false, NOMINAL), FALLBACK_RADAR);   // held
  EXPECT_EQ(sm.step(false, false, NOMINAL), NOMINAL);                 // 5th healthy frame: recovered
  EXPECT_EQ(sm.step(false, false, DEGRADED), DEGRADED);               // partial degradation passes at once
}

TEST(Monitor, FrameChangeMatchesPythonAndFlagsFrozen) {
  // expected values from rcf.monitor.FrameChange on the same patterns (exact integer arithmetic both sides)
  FrameChange fc;
  const int seq[] = {0, 2, 1, 9, 9};
  const double expected[] = {std::numeric_limits<double>::infinity(), 51.28346726190476, 99.99799107142857,
                             113.1175548735119, 0.0};
  for (int i = 0; i < 5; ++i) {
    const auto img = makePattern(seq[i]);
    EXPECT_EQ(fc.update(img.data(), W, H), expected[i]) << "step " << i;
  }
  fc.reset();
  EXPECT_TRUE(std::isinf(fc.update(makePattern(1).data(), W, H)));
  const auto img = makePattern(0);
  const Assessment a = assess(img.data(), W, H, 50, Thresholds{}, /*frozen=*/true);
  EXPECT_TRUE(a.camera_lost);
  EXPECT_EQ(a.mode, FALLBACK_RADAR);
  EXPECT_EQ(a.reasons, 0);
}

TEST(Monitor, StreamWatchdogEntersFallbackAtOnce) {
  ModeStateMachine sm(2, 3);
  EXPECT_EQ(sm.step(false, false, NOMINAL), NOMINAL);
  EXPECT_EQ(sm.step(true, false, FALLBACK_RADAR, /*camera_stream_lost=*/true), FALLBACK_RADAR);   // one step
  for (int i = 0; i < 2; ++i) EXPECT_EQ(sm.step(false, false, NOMINAL), FALLBACK_RADAR);
  EXPECT_EQ(sm.step(false, false, NOMINAL), NOMINAL);
  EXPECT_EQ(sm.step(false, false, NOMINAL, false, /*radar_stream_lost=*/true), FALLBACK_CAMERA);
  const auto img = makePattern(0);
  EXPECT_TRUE(assess(img.data(), W, H, 50, Thresholds{}, false, /*radar_stream_lost=*/true).radar_lost);
}

TEST(Monitor, TemporalBlockageMatchesPython) {
  // expected from rcf.monitor.TemporalBlockage on the same patterns, times and speeds (exact integer sums both sides)
  struct Step { double t; int pid; double speed; double share; bool blocked; };
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const Step seq[] = {{0.00, 1, 10, nan, false}, {0.25, 2, 10, nan, false}, {0.50, 1, 10, nan, false},
                      {0.75, 2, 10, nan, false}, {1.00, 1, 10, 1.0, false}, {1.25, 2, 10, 1.0, true},
                      {1.50, 9, 10, 0.0, true}, {1.75, 9, 10, 0.0, false}, {2.00, 9, 10, 0.0, false},
                      {2.25, 9, 10, 0.0, false}, {2.50, 9, 10, 0.7857142857142857, false},
                      {2.75, 9, 10, 0.7857142857142857, true}, {3.00, 9, 0.0, nan, true},
                      {3.25, 9, 10, 0.7857142857142857, true}, {3.50, 1, 10, 0.0, true},
                      {3.75, 2, 10, 0.0, false}, {4.00, 1, 10, 0.0, false}, {4.25, 2, 10, 0.0, false},
                      {4.50, 1, 10, 1.0, false}};
  TemporalBlockage tb;
  for (const auto& s : seq) {
    const auto img = makePattern(s.pid);
    EXPECT_EQ(tb.update(s.t, img.data(), W, H, s.speed), s.blocked) << "t " << s.t;
    if (std::isnan(s.share)) EXPECT_TRUE(std::isnan(tb.share())) << "t " << s.t;
    else EXPECT_EQ(tb.share(), s.share) << "t " << s.t;
  }
  const auto img = makePattern(1);
  EXPECT_EQ(assess(img.data(), W, H, 50, Thresholds{}, false, false, /*blocked=*/true).reasons, CAM_BLOCKED);
  EXPECT_EQ(assess(img.data(), W, H, 50, Thresholds{}, false, false, true).mode, DEGRADED);
}

TEST(Monitor, OddSpeedLimitAndUnavailableMatchPython) {
  OddCheck odd;
  const double seq[] = {10.0, 19.4, 19.5, 19.0, 18.9, 18.8, 19.5};   // 70 km/h = 19.44 m/s, released below 18.89
  const bool want[] = {false, false, true, true, true, false, true};
  for (int i = 0; i < 7; ++i) EXPECT_EQ(odd.update(seq[i]), want[i]) << "step " << i;
  ModeStateMachine sm(2, 3);
  EXPECT_EQ(sm.step(false, false, NOMINAL), NOMINAL);
  EXPECT_EQ(sm.step(false, false, NOMINAL, false, false, true), UNAVAILABLE);   // at once, no debounce
  EXPECT_EQ(sm.step(false, false, NOMINAL, false, false, true), UNAVAILABLE);
  EXPECT_EQ(sm.step(false, false, NOMINAL), UNAVAILABLE);
  EXPECT_EQ(sm.step(false, false, NOMINAL), UNAVAILABLE);
  EXPECT_EQ(sm.step(false, false, NOMINAL), NOMINAL);   // recovery after 3 healthy frames
}

TEST(Monitor, EgoInconsistencyDegradesAndKeepsFallbacks) {
  const auto img = makePattern(0);
  const Thresholds t;
  const Assessment a0 = assess(img.data(), W, H, 50, t);
  const Assessment a1 = assess(img.data(), W, H, 50, t, false, false, false, true);
  EXPECT_EQ(a1.reasons, static_cast<std::uint8_t>(a0.reasons | EGO_INCONSISTENT));
  if (!a0.camera_lost && !a0.radar_lost) {
    EXPECT_EQ(a1.mode, DEGRADED);
  }
  const Assessment lost = assess(img.data(), W, H, 0, t, false, false, false, true);   // radar lost wins
  EXPECT_EQ(lost.mode, a0.camera_lost ? UNAVAILABLE : FALLBACK_CAMERA);
}
