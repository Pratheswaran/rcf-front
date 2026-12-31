// ROS 2 node: radar health from vehicle dynamics (v1.1, REQ_SYS_007 / REQ_SYS_008).
//
// Subscribes  /radar/front/points     sensor_msgs/PointCloud2 (raw scan, radar frame; fields x, y, vx, vy)
//             /vehicle/wheel_speeds   sensor_msgs/JointState  (velocity = [fl, fr, rl, rr] rpm; rear wheels used)
//             /vehicle/imu            sensor_msgs/Imu         (angular_velocity.z = yaw rate)
//             /tf, /tf_static         base_link -> radar_front: the radar mounting (parameters mount_* until received)
// Publishes   /ego/radar_health       rcf_msgs/RadarHealth, one per radar scan, stamped with the scan time
//
// Per scan: radar Doppler ego-velocity (RANSAC over stationary returns, lever arm removed; rcf::ego::radar_ego),
// rear-wheel speed and IMU yaw rate interpolated at the scan time, then
//   * ConsistencyMonitor: |v_can - v_radar| > 0.5 m/s for > 1 s -> INCONSISTENT (REQ_SYS_008)
//   * MisalignmentEstimator: angle(expected sensor velocity from wheels + yaw rate) - angle(measured) (REQ_SYS_007)
// It is independent of ego_motion_node's EKF on purpose: the EKF fuses the wheels, and a check against the wheels
// must not see the wheels through the EKF. A scan is processed once wheel and IMU samples later than its stamp have
// arrived, so the result does not depend on message arrival order; after max_wait_s it is processed anyway, and a
// signal that does not cover the scan time is NaN, which both checks ignore (missing data is not evidence).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <exception>
#include <limits>
#include <memory>
#include <string>
#include <utility>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <tf2_msgs/msg/tf_message.hpp>

#include "rcf_ego_motion/radar_ego.hpp"
#include "rcf_ego_motion/radar_health.hpp"
#include "rcf_ego_motion/vehicle_signals.hpp"
#include "rcf_msgs/msg/radar_health.hpp"

using rcf_msgs::msg::RadarHealth;
using sensor_msgs::msg::Imu;
using sensor_msgs::msg::JointState;
using sensor_msgs::msg::PointCloud2;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

double toSec(const builtin_interfaces::msg::Time& t) {
  return static_cast<double>(t.sec) + static_cast<double>(t.nanosec) * 1e-9;
}

// Linear interpolation inside the sample range, NaN outside (as numpy.interp with left/right = NaN).
double interpAt(const std::deque<std::pair<double, double>>& s, double t) {
  if (s.empty() || t < s.front().first || t > s.back().first) return kNaN;
  const auto it = std::lower_bound(s.begin(), s.end(), t, [](const auto& a, double v) { return a.first < v; });
  if (it->first == t || it == s.begin()) return it->second;
  const auto& b = *it;
  const auto& a = *(it - 1);
  return a.second + (b.second - a.second) * (t - a.first) / (b.first - a.first);
}

void keepRecent(std::deque<std::pair<double, double>>* s, double horizon_s) {
  while (s->size() > 2 && s->back().first - s->front().first > horizon_s) s->pop_front();
}

}  // namespace

class RadarHealthNode : public rclcpp::Node {
 public:
  RadarHealthNode() : Node("radar_health") {
    cal_.wheel_radius_m = declare_parameter("wheel_radius_m", cal_.wheel_radius_m);
    cal_.wheel_delay_s = declare_parameter("wheel_delay_s", cal_.wheel_delay_s);
    cal_.imu_sign = declare_parameter("imu_sign", cal_.imu_sign);
    sign_ = declare_parameter("doppler_sign", 1.0);   // tools/ego/radar_ego_study.py: forward driving -> v_x > 0
    radar_frame_ = declare_parameter("radar_frame", std::string("radar_front"));
    mount_xy_ = Eigen::Vector2d(declare_parameter("mount_x", 3.412), declare_parameter("mount_y", 0.0));
    const double yaw = declare_parameter("mount_yaw", 0.0);
    r2_ << std::cos(yaw), -std::sin(yaw), std::sin(yaw), std::cos(yaw);
    max_wait_s_ = declare_parameter("max_wait_s", 0.3);
    rcf::ego::ConsistencyParams cp;
    cp.threshold_mps = declare_parameter("consistency_threshold_mps", cp.threshold_mps);
    cp.hold_s = declare_parameter("consistency_hold_s", cp.hold_s);
    cp.clear_s = declare_parameter("consistency_clear_s", cp.clear_s);
    cp.max_gap_s = declare_parameter("consistency_max_gap_s", cp.max_gap_s);
    cons_ = rcf::ego::ConsistencyMonitor(cp);

    pub_ = create_publisher<RadarHealth>("/ego/radar_health", rclcpp::QoS(50));
    const auto qos = rclcpp::SensorDataQoS().keep_last(200);
    wheel_sub_ = create_subscription<JointState>("/vehicle/wheel_speeds", qos, [this](const JointState::ConstSharedPtr& m) {
      if (m->velocity.size() < 4) return;
      wheel_.emplace_back(toSec(m->header.stamp) - cal_.wheel_delay_s,
                          rcf::ego::rpmToMps(0.5 * (m->velocity[2] + m->velocity[3]), cal_.wheel_radius_m));
      keepRecent(&wheel_, 3.0);
      processPending(false);
    });
    imu_sub_ = create_subscription<Imu>("/vehicle/imu", qos, [this](const Imu::ConstSharedPtr& m) {
      imu_.emplace_back(toSec(m->header.stamp), cal_.imu_sign * m->angular_velocity.z);
      keepRecent(&imu_, 3.0);
      processPending(false);
    });
    radar_sub_ = create_subscription<PointCloud2>("/radar/front/points", rclcpp::SensorDataQoS().keep_last(20),
                                                  [this](const PointCloud2::ConstSharedPtr& m) {
                                                    pending_.push_back({m, std::chrono::steady_clock::now()});
                                                    processPending(false);
                                                  });
    auto on_tf = [this](const tf2_msgs::msg::TFMessage::ConstSharedPtr& m) { onTf(*m); };
    tf_sub_ = create_subscription<tf2_msgs::msg::TFMessage>("/tf", rclcpp::QoS(100), on_tf);
    tf_static_sub_ = create_subscription<tf2_msgs::msg::TFMessage>("/tf_static", rclcpp::QoS(10).transient_local(), on_tf);
    timer_ = create_wall_timer(std::chrono::milliseconds(20), [this] { processPending(true); });
    RCLCPP_INFO(get_logger(), "radar_health: wheel radius %.3f m, Doppler sign %+.0f, consistency %.2f m/s for %.2f s",
                cal_.wheel_radius_m, sign_, cp.threshold_mps, cp.hold_s);
  }

  ~RadarHealthNode() override {
    (void)std::printf("radar_health: %zu scans (%zu valid radar fits, %zu inconsistent, %zu misalignment scans used, "
                      "%zu without wheel or IMU data); misalignment estimate %.3f deg; mounting from %s\n",
                      scans_, valid_, inconsistent_, est_.count(), no_vehicle_, est_.estimate() * 180.0 / M_PI,
                      mount_from_tf_ ? "/tf" : "parameters");
    (void)std::fflush(stdout);
  }

 private:
  struct Pending {
    PointCloud2::ConstSharedPtr msg;
    std::chrono::steady_clock::time_point arrival;
  };

  void onTf(const tf2_msgs::msg::TFMessage& msg) {
    for (const auto& tr : msg.transforms) {
      if (tr.header.frame_id != "base_link" || tr.child_frame_id != radar_frame_) continue;
      const auto& q = tr.transform.rotation;
      const Eigen::Matrix3d r = Eigen::Quaterniond(q.w, q.x, q.y, q.z).normalized().toRotationMatrix();
      r2_ = r.topLeftCorner<2, 2>();
      mount_xy_ = Eigen::Vector2d(tr.transform.translation.x, tr.transform.translation.y);
      mount_from_tf_ = true;
    }
  }

  // Process scans in arrival order once wheel and IMU samples newer than the scan exist, or after max_wait_s.
  void processPending(bool timer) {
    while (!pending_.empty()) {
      const Pending& p = pending_.front();
      const double t = toSec(p.msg->header.stamp);
      const bool covered = !wheel_.empty() && !imu_.empty() && wheel_.back().first >= t && imu_.back().first >= t;
      const bool timed_out =
          timer && std::chrono::duration<double>(std::chrono::steady_clock::now() - p.arrival).count() > max_wait_s_;
      if (!covered && !timed_out) return;
      process(*p.msg, t);
      pending_.pop_front();
    }
  }

  void process(const PointCloud2& msg, double t) {
    RadarHealth h;
    h.header = msg.header;
    h.v_can = interpAt(wheel_, t);
    h.yaw_rate = interpAt(imu_, t);
    h.points = static_cast<std::uint16_t>(std::min<std::size_t>(msg.width * msg.height, 65535));
    h.v_radar = kNaN;
    h.scan_misalignment_deg = kNaN;
    const auto n = static_cast<Eigen::Index>(msg.width * msg.height);
    Eigen::VectorXd x(n), y(n), vx(n), vy(n);
    try {
      sensor_msgs::PointCloud2ConstIterator<float> ix(msg, "x"), iy(msg, "y"), ivx(msg, "vx"), ivy(msg, "vy");
      for (Eigen::Index i = 0; i < n; ++i, ++ix, ++iy, ++ivx, ++ivy) {
        x(i) = *ix;
        y(i) = *iy;
        vx(i) = *ivx;
        vy(i) = *ivy;
      }
    } catch (const std::exception& e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "radar scan without x/y/vx/vy: %s", e.what());
      return;
    }
    auto g = rcf::ego::radialGeometry(x, y, vx, vy);
    g.vr *= sign_;
    const auto fit = rcf::ego::ransacSensorVelocity(g.u, g.vr, rcf::ego::RansacParams{}, std::nullopt, seed_++);
    h.radar_fit_valid = fit.valid;
    h.ransac_inliers = static_cast<std::uint16_t>(std::max(0, fit.n_inliers()));
    const bool have_vehicle = !std::isnan(h.v_can) && !std::isnan(h.yaw_rate);
    no_vehicle_ += !have_vehicle;
    if (fit.valid) {
      ++valid_;
      const Eigen::Vector2d v_axes = r2_ * fit.v_s;
      if (!std::isnan(h.yaw_rate)) h.v_radar = rcf::ego::sensorToEgoVelocity(v_axes, mount_xy_, h.yaw_rate).x();
      if (have_vehicle) {
        const double a =
            rcf::ego::scanAngle(rcf::ego::expectedSensorVelocity(h.v_can, h.yaw_rate, mount_xy_, r2_), fit.v_s);
        h.scan_misalignment_deg = a * 180.0 / M_PI;
        h.scan_used = est_.update(a, h.v_can, h.yaw_rate);
      }
    }
    h.consistency = static_cast<std::uint8_t>(cons_.update(t, h.v_can, h.v_radar));
    inconsistent_ += h.consistency == RadarHealth::INCONSISTENT;
    h.misalignment_deg = est_.estimate() * 180.0 / M_PI;
    h.misalignment_scans = static_cast<std::uint32_t>(est_.count());
    pub_->publish(h);
    ++scans_;
  }

  rcf::ego::VehicleCalibration cal_;
  double sign_ = 1.0, max_wait_s_ = 0.3;
  std::string radar_frame_;
  Eigen::Vector2d mount_xy_;
  Eigen::Matrix2d r2_;
  bool mount_from_tf_ = false;
  std::uint32_t seed_ = 0;
  std::deque<std::pair<double, double>> wheel_, imu_;
  std::deque<Pending> pending_;
  rcf::ego::ConsistencyMonitor cons_;
  rcf::ego::MisalignmentEstimator est_;
  std::size_t scans_ = 0, valid_ = 0, inconsistent_ = 0, no_vehicle_ = 0;
  rclcpp::Publisher<RadarHealth>::SharedPtr pub_;
  rclcpp::Subscription<JointState>::SharedPtr wheel_sub_;
  rclcpp::Subscription<Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<PointCloud2>::SharedPtr radar_sub_;
  rclcpp::Subscription<tf2_msgs::msg::TFMessage>::SharedPtr tf_sub_, tf_static_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char** argv) {
  // no exception may leave main (bugprone-exception-escape): report it and exit with an error code
  try {
    rclcpp::init(argc, argv);
    {
      auto node = std::make_shared<RadarHealthNode>();
      rclcpp::spin(node);
    }
    rclcpp::shutdown();
    return 0;
  } catch (const std::exception& e) {
    RCLCPP_FATAL(rclcpp::get_logger("radar_health_node"), "%s", e.what());
  } catch (...) {
    RCLCPP_FATAL(rclcpp::get_logger("radar_health_node"), "unknown exception");
  }
  return 1;
}
