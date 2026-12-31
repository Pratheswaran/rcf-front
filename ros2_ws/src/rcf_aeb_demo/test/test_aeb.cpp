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
Sim simulate(double v0, double gap0, bool degraded = false, double dt = 0.08, const AebParams& p = AebParams{}) {
  Aeb aeb(p);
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
  AebParams ttc_only;   // TTC-only staging (default before ADR-0021)
  ttc_only.use_required_decel = false;
  const Sim s = simulate(13.9, 50.0, false, 0.08, ttc_only);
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

TEST(Aeb, RequiredDecelStagingMatchesPython) {
  // fixed-TTC staging collides at 80 km/h even with instant 9 m/s^2 braking (toy model)
  AebParams ttc_only;
  ttc_only.use_required_decel = false;
  EXPECT_LE(simulate(22.2, 150.0, false, 0.08, ttc_only).min_gap, 0.0);
  AebParams on;   // ADR-0021 staging without the ADR-0022 path-uncertainty gate
  on.use_path_uncertainty = false;
  const Sim s = simulate(22.2, 150.0, false, 0.08, on);
  const auto c = changes(s);
  // Python reference (simulate_approach(22.2, 150.0, params=AebParams(use_required_decel=True))):
  // STANDBY 0.00, FCW 2.72, FULL 4.56, OFF 7.04 (stopped), minimum gap 22.272 m
  ASSERT_EQ(c.size(), 4u);
  const State want[] = {STANDBY, FCW, FULL_BRAKE, OFF};
  const double t_want[] = {0.0, 2.72, 4.56, 7.04};
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_EQ(c[i].second, want[i]);
    EXPECT_NEAR(c[i].first, t_want[i], 1e-9);
  }
  EXPECT_NEAR(s.min_gap, 22.272, 0.005);
}

TEST(Aeb, RequiredDecelEffectiveFormula) {
  const Target tg{1, 3.4 + 2.25 + 30.0, 0.0, 0.0, 0.0, 4.5, 1.9, 0.99};   // stopped car, gap 30 m
  const PathTtc r = pathTtc(tg, 20.0, 0.0, AebParams{});
  EXPECT_NEAR(r.ttc, 1.5, 1e-9);
  EXPECT_NEAR(r.required_decel, 400.0 / 60.0, 1e-9);
  EXPECT_NEAR(r.required_decel_eff, 400.0 / (2.0 * (30.0 - 1.5 - 20.0 * 0.5)), 1e-9);
}

TEST(Aeb, PathUncertaintyGateMatchesPython) {
  // ADR-0022 default: pre-braking at 2 m/s^2 while the centred car is not yet confirmed (x > 51 m), then full
  // Python reference (simulate_approach(22.2, 150.0)): STANDBY 0.00, FCW 2.72, FULL 4.96, OFF 7.28, min gap 15.4688 m
  const Sim s = simulate(22.2, 150.0);
  const auto c = changes(s);
  ASSERT_EQ(c.size(), 4u);
  const State want[] = {STANDBY, FCW, FULL_BRAKE, OFF};
  const double t_want[] = {0.0, 2.72, 4.96, 7.28};
  for (std::size_t i = 0; i < 4; ++i) {
    EXPECT_EQ(c[i].second, want[i]);
    EXPECT_NEAR(c[i].first, t_want[i], 1e-9);
  }
  EXPECT_NEAR(s.min_gap, 15.4688, 0.005);
}

TEST(Aeb, UnconfirmedObjectGetsPrebrakeNotFullBraking) {
  // CARLA pass-through finding: 80 km/h on a right-hand curve, parked car 1.8 m from the predicted path at 50 m
  const double w = -0.161, v = 22.2, x = 50.0;
  const Target tg{7, x, -1.8 + 0.5 * (w / v) * x * x, 0.0, 0.0, 4.5, 1.9, 0.99};
  EXPECT_GE(pathTtc(tg, v, w, AebParams{}).required_decel_eff, AebParams{}.req_full);
  EXPECT_FALSE(pathConfirmed(tg, v, w, AebParams{}));
  AebParams off;
  off.use_path_uncertainty = false;
  for (const auto& [p, want_state, want_decel] :
       {std::tuple{AebParams{}, FCW, 2.0}, std::tuple{off, FULL_BRAKE, 9.0}}) {
    Aeb aeb(p);
    State max_state = OFF;
    double max_decel = 0.0;
    for (int i = 0; i < 20; ++i) {
      const Command c = aeb.step(0.05 * i, v, w, {tg});
      max_state = std::max(max_state, c.state);
      max_decel = std::max(max_decel, c.requested_decel);
    }
    EXPECT_EQ(max_state, want_state);
    EXPECT_DOUBLE_EQ(max_decel, want_decel);
  }
}
