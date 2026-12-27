#include <gtest/gtest.h>

#include <algorithm>
#include <random>

#include "rcf_ego_motion/reorder_buffer.hpp"

using rcf::ego::MeasEvent;
using rcf::ego::MeasKind;
using rcf::ego::ReorderBuffer;

TEST(ReorderBuffer, ShuffledWithinWindowComesOutSorted) {
  std::vector<MeasEvent> ev;
  for (int i = 0; i < 2000; ++i) ev.push_back({0.01 * i, static_cast<MeasKind>(i % 3), static_cast<double>(i)});
  std::vector<MeasEvent> arrival = ev;
  std::mt19937 gen(3);
  std::uniform_real_distribution<double> jitter(0.0, 0.015);   // arrival delay < 20 ms window
  std::vector<std::pair<double, MeasEvent>> keyed;
  for (const auto& e : ev) keyed.emplace_back(e.t + jitter(gen), e);
  std::stable_sort(keyed.begin(), keyed.end(), [](auto& a, auto& b) { return a.first < b.first; });
  ReorderBuffer buf(0.02);
  std::vector<MeasEvent> out;
  for (const auto& [_, e] : keyed) {
    auto r = buf.push(e);
    out.insert(out.end(), r.begin(), r.end());
  }
  auto r = buf.flush();
  out.insert(out.end(), r.begin(), r.end());
  ASSERT_EQ(out.size(), ev.size());
  for (std::size_t i = 0; i < ev.size(); ++i) EXPECT_EQ(out[i].value, ev[i].value) << i;
  EXPECT_EQ(buf.droppedLate(), 0u);
  EXPECT_GT(buf.reordered(), 0u);
  EXPECT_LT(buf.maxLatenessS(), 0.02);
}

TEST(ReorderBuffer, HoldsForTheWindowThenReleases) {
  ReorderBuffer buf(0.02);
  EXPECT_TRUE(buf.push({1.000, MeasKind::kWheel, 1}).empty());
  EXPECT_TRUE(buf.push({1.010, MeasKind::kImu, 2}).empty());
  const auto r = buf.push({1.025, MeasKind::kWheel, 3});   // 1.000 is now 25 ms old -> released
  ASSERT_EQ(r.size(), 1u);
  EXPECT_EQ(r[0].value, 1);
  EXPECT_EQ(buf.held(), 2u);
}

TEST(ReorderBuffer, DropsEventsOlderThanAlreadyReleased) {
  ReorderBuffer buf(0.02);
  buf.push({1.000, MeasKind::kWheel, 1});
  buf.push({1.050, MeasKind::kWheel, 2});   // releases 1.000
  EXPECT_TRUE(buf.push({0.990, MeasKind::kImu, 3}).empty());
  EXPECT_EQ(buf.droppedLate(), 1u);
}

TEST(ReorderBuffer, EqualStampsKeepArrivalOrder) {
  ReorderBuffer buf(0.0);
  std::vector<MeasEvent> out;
  for (int i = 0; i < 3; ++i) {
    auto r = buf.push({1.0, static_cast<MeasKind>(i), static_cast<double>(i)});
    out.insert(out.end(), r.begin(), r.end());
  }
  ASSERT_EQ(out.size(), 3u);
  for (int i = 0; i < 3; ++i) EXPECT_EQ(out[static_cast<std::size_t>(i)].value, i);
}
