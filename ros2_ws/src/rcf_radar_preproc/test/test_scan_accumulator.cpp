#include <gtest/gtest.h>

#include <cmath>

#include "rcf_radar_preproc/odometry.hpp"
#include "rcf_radar_preproc/scan_accumulator.hpp"

using rcf::radar::EgoOdometry;
using rcf::radar::ScanAccumulator;
using rcf::radar::ScanInput;

TEST(EgoOdometry, StraightLineAndInterpolation) {
  EgoOdometry odo;
  for (int i = 0; i <= 100; ++i) odo.add(0.01 * i, 10.0, 0.0);   // 1 s at 10 m/s
  const auto p = odo.poseAt(0.555);
  ASSERT_TRUE(p);
  EXPECT_NEAR(p->x, 5.55, 1e-9);
  EXPECT_NEAR(p->y, 0.0, 1e-12);
  const auto q = odo.poseAt(1.1);   // extrapolated 0.1 s
  EXPECT_NEAR(q->x, 11.0, 1e-9);
  EXPECT_FALSE(odo.poseAt(-0.1));
}

TEST(EgoOdometry, ConstantTurnFollowsTheCircle) {
  EgoOdometry odo;
  const double v = 10.0, r = 0.5;   // radius 20 m
  for (int i = 0; i <= 200; ++i) odo.add(0.005 * i, v, r);
  const auto p = odo.poseAt(1.0);
  EXPECT_NEAR(p->yaw, 0.5, 1e-9);
  EXPECT_NEAR(p->x, (v / r) * std::sin(0.5), 1e-4);
  EXPECT_NEAR(p->y, (v / r) * (1 - std::cos(0.5)), 1e-4);
}

namespace {
ScanInput scanWithPoint(std::int64_t ts_us, double x, double y, double vx = 0.0) {
  ScanInput s;
  s.timestamp_us = ts_us;
  s.xyz = Eigen::MatrixX3d(1, 3);
  s.xyz << x, y, 0.0;
  s.vx_comp = Eigen::VectorXd::Constant(1, vx);
  s.vy_comp = Eigen::VectorXd::Zero(1);
  s.rcs = Eigen::VectorXd::Constant(1, 5.0);
  return s;
}
}  // namespace

TEST(ScanAccumulator, StaticTargetLinesUpAcrossScans) {
  // car drives at 10 m/s; a static post is 30 m ahead at t=0, so 29 m at t=0.1 and 28 m at t=0.2
  EgoOdometry odo;
  for (int i = 0; i <= 30; ++i) odo.add(0.01 * i, 10.0, 0.0);
  ScanAccumulator acc(Eigen::Matrix4d::Identity(), 5, 0.5);
  acc.addScan(scanWithPoint(0, 30.0, 0.0), odo);
  acc.addScan(scanWithPoint(100000, 29.0, 0.0), odo);
  const auto out = acc.addScan(scanWithPoint(200000, 28.0, 0.0), odo);
  ASSERT_TRUE(out);
  ASSERT_EQ(out->xyz.rows(), 3);
  EXPECT_EQ(out->scans_used, 3);
  for (int i = 0; i < 3; ++i) EXPECT_NEAR(out->xyz(i, 0), 28.0, 1e-9) << i;   // all at the newest position
  EXPECT_NEAR(out->age_s(2), 0.2, 1e-12);
  EXPECT_NEAR(out->rcs(1), 5.0, 1e-12);
}

TEST(ScanAccumulator, DropsScansOlderThanMaxAgeAndKeepsAtMostMaxScans) {
  EgoOdometry odo;
  for (int i = 0; i <= 200; ++i) odo.add(0.01 * i, 5.0, 0.0);
  ScanAccumulator acc(Eigen::Matrix4d::Identity(), 3, 0.25);
  std::optional<rcf::radar::AccumulatedOutput> out;
  for (int k = 0; k < 10; ++k) out = acc.addScan(scanWithPoint(k * 77000, 20.0, 1.0), odo);
  ASSERT_TRUE(out);
  EXPECT_EQ(out->scans_used, 3);   // 0.693 s minus 2 x 77 ms is within 0.25 s; the 3-scan cap applies
}

TEST(ScanAccumulator, NoPoseYetReturnsNothing) {
  EgoOdometry odo;
  ScanAccumulator acc(Eigen::Matrix4d::Identity());
  EXPECT_FALSE(acc.addScan(scanWithPoint(0, 10.0, 0.0), odo));
}

TEST(ScanAccumulator, MountRotationAppliedToVelocity) {
  EgoOdometry odo;
  odo.add(0.0, 0.0, 0.0);
  Eigen::Matrix4d mount = Eigen::Matrix4d::Identity();
  mount(0, 0) = 0.0; mount(0, 1) = -1.0; mount(1, 0) = 1.0; mount(1, 1) = 0.0;   // radar yawed 90 deg left
  ScanAccumulator acc(mount);
  const auto out = acc.addScan(scanWithPoint(0, 10.0, 0.0, 3.0), odo);
  ASSERT_TRUE(out);
  EXPECT_NEAR(out->v_ego(0, 0), 0.0, 1e-12);
  EXPECT_NEAR(out->v_ego(0, 1), 3.0, 1e-12);
  EXPECT_NEAR(out->xyz(0, 1), 10.0, 1e-12);
}

TEST(ScanAccumulator, SetMountClearsKeptScans) {
  EgoOdometry odo;
  for (int i = 0; i <= 30; ++i) odo.add(0.01 * i, 10.0, 0.0);
  ScanAccumulator acc(Eigen::Matrix4d::Identity());
  acc.addScan(scanWithPoint(0, 30.0, 0.0), odo);
  Eigen::Matrix4d m = Eigen::Matrix4d::Identity();
  m(0, 3) = 3.4;
  acc.setMount(m);
  const auto out = acc.addScan(scanWithPoint(100000, 29.0, 0.0), odo);
  ASSERT_TRUE(out);
  EXPECT_EQ(out->scans_used, 1);
  EXPECT_NEAR(out->xyz(0, 0), 32.4, 1e-12);
}
