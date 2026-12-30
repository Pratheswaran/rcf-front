// Behaviour tests of the AEB demo logic: the same scenarios as perception/tests/test_aeb.py, plus a
// closed-loop trace that must match the Python reference (state change times and stopping gap).
#include <gtest/gtest.h>

#include <cmath>
#include <tuple>
#include <vector>

#include "rcf_aeb_demo/aeb.hpp"

using namespace rcf::aeb;

namespace {
struct Sim {
  std::vector<std::tuple<double, State, double, double>> log;   // t, state, gap, ego_v
  double min_gap;
};

// Mirror of rcf.aeb.simulate_approach
Sim simulate(double v0, double gap0, bool degraded = false, double dt = 0.08) {
  Aeb aeb;
  double ego_x = 0.0, v = v0, obj_x = gap0 + 3.4 + 2.25, t = 0.0;
  Sim s{{}, std::numeric_limits<double>::infinity()};
  while (t <= 12.0) {
    const Target tg{1, obj_x - ego_x, 0.0, 0.0, 0.0, 4.5, 1.9, 0.99};
    const Command c = aeb.step(t, v, 0.0, {tg}, degraded);
    const double gap = obj_x - ego_x - 2.25 - 3.4;
    s.min_gap = std::min(s.min_gap, gap);
    s.log.emplace_back(t, c.state, gap, v);
    if (gap <= 0) break;
    v = std::max(0.0, v - c.requested_decel * dt);
    ego_x += v * dt;
    t += dt;
  }
  return s;
}

std::vector<std::pair<double, State>> changes(const Sim& s) {
  std::vector<std::pair<double, State>> out;
  for (const auto& [t, st, gap, v] : s.log)
    if (out.empty() || out.back().second != st) out.emplace_back(t, st);
  return out;
}
}  // namespace

TEST(Aeb, StationaryTargetStagedBrakingMatchesPython) {
  const Sim s = simulate(13.9, 50.0);
  const auto c = changes(s);
  // Python reference (rcf.aeb.simulate_approach(13.9, 50.0)): STANDBY 0.00, FCW 1.20, PARTIAL 2.16,
  // FULL 3.12, OFF 4.24 (stopped), minimum gap 3.41 m
  ASSERT_EQ(c.size(), 5u);
  const State want[] = {STANDBY, FCW, PARTIAL_BRAKE, FULL_BRAKE, OFF};
  const double t_want[] = {0.0, 1.20, 2.16, 3.12, 4.24};
  for (std::size_t i = 0; i < 5; ++i) {
    EXPECT_EQ(c[i].second, want[i]);
    EXPECT_NEAR(c[i].first, t_want[i], 1e-9);
  }
  EXPECT_NEAR(s.min_gap, 3.41, 0.005);
}

TEST(Aeb, DegradedWarnsButNeverBrakes) {
  const Sim s = simulate(13.9, 50.0, true);
  State mx = OFF;
  for (const auto& e : s.log) mx = std::max(mx, std::get<1>(e));
  EXPECT_EQ(mx, FCW);
  EXPECT_LE(s.min_gap, 0.0);
}

TEST(Aeb, ParkedCarOnCurveOutsidePath) {
  AebParams curved, straight;
  straight.curved_path = false;
  const Target tg{1, 25.0, 0.0, 0.0, 0.0, 4.5, 1.9, 0.99};
  EXPECT_TRUE(std::isinf(pathTtc(tg, 10.0, 0.2, curved).ttc));
  EXPECT_LT(pathTtc(tg, 10.0, 0.2, straight).ttc, 2.6);
  const Target on_arc{2, 25.0, 0.5 * 0.02 * 25.0 * 25.0, 0.0, 0.0, 4.5, 1.9, 0.99};
  EXPECT_FALSE(std::isinf(pathTtc(on_arc, 10.0, 0.2, curved).ttc));
}

TEST(Aeb, OneFrameGhostIsFiltered) {
  Aeb aeb;
  const Target ghost{5, 10.0, 0.0, 0.0, 0.0, 4.5, 1.9, 0.99};
  EXPECT_EQ(aeb.step(0.0, 14.0, 0.0, {}).state, STANDBY);
  EXPECT_EQ(aeb.step(0.08, 14.0, 0.0, {ghost}).state, STANDBY);
  EXPECT_EQ(aeb.step(0.16, 14.0, 0.0, {}).state, STANDBY);
  EXPECT_EQ(aeb.step(0.24, 14.0, 0.0, {}).state, STANDBY);
}

TEST(Aeb, LowSpeedOffAndLowExistenceIgnored) {
  Aeb aeb;
  EXPECT_EQ(aeb.step(0.0, 2.0, 0.0, {{1, 6.0, 0.0, 0.0, 0.0, 4.5, 1.9, 0.99}}).state, OFF);
  Command c{};
  for (int k = 0; k < 5; ++k) c = aeb.step(0.1 * (k + 1), 14.0, 0.0, {{2, 10.0, 0.0, 0.0, 0.0, 4.5, 1.9, 0.3}});
  EXPECT_EQ(c.state, STANDBY);
  EXPECT_EQ(c.target_id, 0u);
}

TEST(Aeb, ReleaseAfterThreatClears) {
  Aeb aeb;
  Command c{};
  for (int k = 0; k < 4; ++k) c = aeb.step(0.08 * k, 14.0, 0.0, {{1, 30.0, 0.0, 3.0, 0.0, 4.5, 1.9, 0.99}});
  EXPECT_EQ(c.state, FCW);
  std::vector<State> seq;
  for (int k = 0; k < 6; ++k) seq.push_back(aeb.step(0.32 + 0.08 * k, 14.0, 0.0, {{1, 30.0, 0.0, 14.0, 0.0, 4.5, 1.9, 0.99}}).state);
  EXPECT_EQ(seq.front(), FCW);
  EXPECT_EQ(seq.back(), STANDBY);
}

TEST(Aeb, OncomingIgnoredByDefault) {
  // oncoming car 20 m ahead in path at 8 m/s towards us, ego 7 m/s (same case as the Python test)
  const Target oncoming{1, 20.0, 0.0, -8.0, 0.0, 4.5, 1.9, 0.9};
  AebParams with;
  with.ignore_oncoming = false;
  EXPECT_LT(pathTtc(oncoming, 7.0, 0.0, with).ttc, 1.0);
  EXPECT_TRUE(std::isinf(pathTtc(oncoming, 7.0, 0.0, AebParams{}).ttc));
  const Target stopped{2, 20.0, 0.0, -1.0, 0.0, 4.5, 1.9, 0.9};
  EXPECT_LT(pathTtc(stopped, 7.0, 0.0, AebParams{}).ttc, 2.6);
}
