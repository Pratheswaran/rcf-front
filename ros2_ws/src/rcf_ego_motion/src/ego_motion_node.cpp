// ROS 2 node: vehicle signals -> speed / yaw-rate EKF -> ego twist.
//
// Subscribes  /vehicle/wheel_speeds  sensor_msgs/JointState  (velocity = [fl, fr, rl, rr] rpm)
//             /vehicle/imu           sensor_msgs/Imu         (angular_velocity.z = yaw rate)
//             /vehicle/steering      sensor_msgs/JointState  (position[0] = steering-wheel angle, rad)
// Publishes   /ego/twist             geometry_msgs/TwistWithCovarianceStamped
//             (linear.x = speed, angular.z = yaw rate, covariance from the filter; one message per
//              processed measurement, stamped with the measurement time)
//
// The algorithm is rcf::ego::EkfStream, the same code verified against the Python reference by the golden
// tests. Measurements from the three topics pass through a ReorderBuffer (default 20 ms window), so the
// filter always sees them in stamp order whatever order the middleware delivers them in. When no message
// has arrived for 0.5 s (end of a replay, sensor outage) the buffer is flushed.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>

#include <geometry_msgs/msg/twist_with_covariance_stamped.hpp>
#include <exception>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/joint_state.hpp>

#include "rcf_ego_motion/ekf.hpp"
#include "rcf_ego_motion/reorder_buffer.hpp"
#include "rcf_ego_motion/vehicle_signals.hpp"

using geometry_msgs::msg::TwistWithCovarianceStamped;
using sensor_msgs::msg::Imu;
using sensor_msgs::msg::JointState;

namespace {

double toSec(const builtin_interfaces::msg::Time& t) {
  return static_cast<double>(t.sec) + static_cast<double>(t.nanosec) * 1e-9;
}

builtin_interfaces::msg::Time toStamp(double s) {
  builtin_interfaces::msg::Time t;
  const double sec = std::floor(s);
  t.sec = static_cast<int32_t>(sec);
  t.nanosec = static_cast<uint32_t>(std::llround((s - sec) * 1e9) % 1000000000LL);
  return t;
}

}  // namespace

class EgoMotionNode : public rclcpp::Node {
 public:
  explicit EgoMotionNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions()) : Node("ego_motion", options) {
    cal_.wheel_radius_m = declare_parameter("wheel_radius_m", cal_.wheel_radius_m);
    cal_.wheel_delay_s = declare_parameter("wheel_delay_s", cal_.wheel_delay_s);
    cal_.steering_ratio = declare_parameter("steering_ratio", cal_.steering_ratio);
    cal_.steering_offset_rad = declare_parameter("steering_offset_rad", cal_.steering_offset_rad);
    cal_.wheelbase_m = declare_parameter("wheelbase_m", cal_.wheelbase_m);
    cal_.imu_sign = declare_parameter("imu_sign", cal_.imu_sign);
    rcf::ego::EkfUse use;
    use.imu = declare_parameter("use_imu", true);
    use.bicycle = declare_parameter("use_steering", true);
    stream_ = rcf::ego::EkfStream(rcf::ego::EkfNoise{}, use);
    window_s_ = declare_parameter("reorder_window_s", 0.02);
    buffer_ = rcf::ego::ReorderBuffer(window_s_);

    pub_ = create_publisher<TwistWithCovarianceStamped>("/ego/twist", rclcpp::QoS(50));
    const auto qos = rclcpp::SensorDataQoS().keep_last(50);
    wheel_sub_ = create_subscription<JointState>("/vehicle/wheel_speeds", qos, [this](const JointState::ConstSharedPtr& m) {
      if (m->velocity.size() < 4) return;
      const double v = rcf::ego::rpmToMps(0.5 * (m->velocity[2] + m->velocity[3]), cal_.wheel_radius_m);
      handle({toSec(m->header.stamp) - cal_.wheel_delay_s, rcf::ego::MeasKind::kWheel, v});
    });
    imu_sub_ = create_subscription<Imu>("/vehicle/imu", qos, [this](const Imu::ConstSharedPtr& m) {
      handle({toSec(m->header.stamp), rcf::ego::MeasKind::kImu, cal_.imu_sign * m->angular_velocity.z});
    });
    steer_sub_ = create_subscription<JointState>("/vehicle/steering", qos, [this](const JointState::ConstSharedPtr& m) {
      if (m->position.empty()) return;
      handle({toSec(m->header.stamp), rcf::ego::MeasKind::kBicycle,
              rcf::ego::steeringToCurvature(m->position[0], cal_)});
    });
    stats_timer_ = create_wall_timer(std::chrono::seconds(5), [this] { logStats(); });
    idle_timer_ = create_wall_timer(std::chrono::milliseconds(100), [this] {
      if (buffer_.held() > 0 && std::chrono::steady_clock::now() - last_arrival_ > std::chrono::milliseconds(500)) {
        for (const auto& e : buffer_.flush()) process(e);   // end of stream: release what is held
      }
    });
    RCLCPP_INFO(get_logger(),
                "ego_motion: wheel radius %.3f m, steering ratio %.2f, IMU %s, steering %s, reorder window %.0f ms",
                cal_.wheel_radius_m, cal_.steering_ratio, use.imu ? "on" : "off", use.bicycle ? "on" : "off",
                window_s_ * 1e3);
  }

  ~EgoMotionNode() override {
    logged_ = 0;
    logStats();
  }

 private:
  void handle(const rcf::ego::MeasEvent& e) {
    last_arrival_ = std::chrono::steady_clock::now();
    for (const auto& r : buffer_.push(e)) process(r);
  }

  void process(const rcf::ego::MeasEvent& e) {
    const auto t0 = std::chrono::steady_clock::now();
    rcf::ego::EkfOutput o{};
    if (!stream_.process(e, &o)) return;

    TwistWithCovarianceStamped msg;
    msg.header.stamp = toStamp(o.t);
    msg.header.frame_id = "base_link";
    msg.twist.twist.linear.x = o.x(0);
    msg.twist.twist.angular.z = o.x(1);
    const auto& p = stream_.filter().covariance();
    msg.twist.covariance[0] = p(0, 0);    // var(v)
    msg.twist.covariance[35] = p(1, 1);   // var(yaw rate)
    pub_->publish(msg);

    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    ++processed_;
    sum_us_ += us;
    max_us_ = std::max(max_us_, us);
  }

  void logStats() {
    if (processed_ == 0 || processed_ == logged_) return;   // only when something changed
    logged_ = processed_;
    RCLCPP_INFO(get_logger(),
                "processed %zu measurements; %zu arrived out of order (max %.1f ms late) and were reordered, "
                "%zu dropped as later than the window; processing mean %.1f us, max %.1f us",
                processed_, buffer_.reordered(), buffer_.maxLatenessS() * 1e3, buffer_.droppedLate(),
                sum_us_ / static_cast<double>(processed_), max_us_);
  }

  rcf::ego::VehicleCalibration cal_;
  rcf::ego::EkfStream stream_;
  rclcpp::Publisher<TwistWithCovarianceStamped>::SharedPtr pub_;
  rclcpp::Subscription<JointState>::SharedPtr wheel_sub_, steer_sub_;
  rclcpp::Subscription<Imu>::SharedPtr imu_sub_;
  rclcpp::TimerBase::SharedPtr stats_timer_, idle_timer_;
  rcf::ego::ReorderBuffer buffer_;
  double window_s_ = 0.02;
  std::chrono::steady_clock::time_point last_arrival_ = std::chrono::steady_clock::now();
  std::size_t processed_ = 0, logged_ = 0;
  double sum_us_ = 0.0, max_us_ = 0.0;
};

int main(int argc, char** argv) {
  // no exception may leave main (bugprone-exception-escape): report it and exit with an error code
  try {
    rclcpp::init(argc, argv);
    {
      auto node = std::make_shared<EgoMotionNode>();
      rclcpp::spin(node);
    }
    rclcpp::shutdown();
    return 0;
  } catch (const std::exception& e) {
    RCLCPP_FATAL(rclcpp::get_logger("ego_motion_node"), "%s", e.what());
  } catch (...) {
    RCLCPP_FATAL(rclcpp::get_logger("ego_motion_node"), "unknown exception");
  }
  return 1;
}
