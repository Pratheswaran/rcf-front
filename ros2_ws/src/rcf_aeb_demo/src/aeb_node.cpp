// ROS 2 node: tracked objects + ego twist -> staged FCW / braking command (AEB demo consumer).
//
// Subscribes  /perception/tracks      rcf_msgs/TrackedObjectArray (tracker_node)
//             /ego/twist              geometry_msgs/TwistWithCovarianceStamped (ego_motion_node)
//             /safety/degraded        std_msgs/Bool (safety monitor; absent = nominal)
// Publishes   /aeb/command            rcf_msgs/AebCommand, one per tracks message
//
// Logic in rcf_aeb_demo/aeb.hpp (C++ port of perception/rcf/aeb). The ego twist used is the newest sample
// not after the tracks stamp; it is rounded to float32 before use so the published command carries exactly
// the inputs of the decision (replay check). NOT a production AEB.
#include <exception>

#include <rclcpp/rclcpp.hpp>

#include <geometry_msgs/msg/twist_with_covariance_stamped.hpp>
#include <rcf_msgs/msg/aeb_command.hpp>
#include <rcf_msgs/msg/tracked_object_array.hpp>
#include <std_msgs/msg/bool.hpp>

#include <array>
#include <chrono>
#include <deque>
#include <vector>

#include "rcf_aeb_demo/aeb.hpp"

using geometry_msgs::msg::TwistWithCovarianceStamped;
using rcf_msgs::msg::AebCommand;
using rcf_msgs::msg::TrackedObjectArray;

namespace {
double toSec(const builtin_interfaces::msg::Time& t) { return t.sec + 1e-9 * t.nanosec; }
const char* kNames[] = {"OFF", "STANDBY", "FCW", "PARTIAL_BRAKE", "FULL_BRAKE"};
}  // namespace

class AebNode : public rclcpp::Node {
 public:
  AebNode() : Node("aeb_node"), aeb_(loadParams()) {
    // cppcheck-suppress useInitializationList ; ROS 2 idiom: entities are created after the Node base exists
    pub_ = create_publisher<AebCommand>("/aeb/command", rclcpp::QoS(10));
    twist_sub_ = create_subscription<TwistWithCovarianceStamped>(
        "/ego/twist", rclcpp::QoS(200), [this](const TwistWithCovarianceStamped::ConstSharedPtr& m) {
          const double t = toSec(m->header.stamp);
          twists_.push_back({t, m->twist.twist.linear.x, m->twist.twist.angular.z});
          while (twists_.size() > 2 && twists_.front().t < t - 2.0) twists_.pop_front();
        });
    degraded_sub_ = create_subscription<std_msgs::msg::Bool>(
        "/safety/degraded", rclcpp::QoS(10), [this](const std_msgs::msg::Bool::ConstSharedPtr& m) { degraded_ = m->data; });
    tracks_sub_ = create_subscription<TrackedObjectArray>(
        "/perception/tracks", rclcpp::QoS(20), [this](const TrackedObjectArray::ConstSharedPtr& m) { onTracks(*m); });
    RCLCPP_INFO(get_logger(), "aeb_node (demo): FCW %.2f s, partial %.2f s, full %.2f s, path %s, oncoming %s",
                aeb_.params().ttc_fcw, aeb_.params().ttc_partial, aeb_.params().ttc_full,
                aeb_.params().curved_path ? "curved" : "straight",
                aeb_.params().ignore_oncoming ? "ignored" : "included");
  }

  ~AebNode() override {
    if (frames_ == 0) return;
    std::printf("aeb_node: %zu frames; frames per state OFF %zu, STANDBY %zu, FCW %zu, PARTIAL %zu, FULL %zu; "
                "activations FCW %zu, braking %zu\n",
                frames_, per_state_[0], per_state_[1], per_state_[2], per_state_[3], per_state_[4], fcw_events_,
                brake_events_);
    (void)std::fflush(stdout);
  }

 private:
  struct Twist {
    double t, v, w;
  };

  rcf::aeb::AebParams loadParams() {
    rcf::aeb::AebParams p;
    p.min_speed = declare_parameter("min_speed", p.min_speed);
    p.ttc_fcw = declare_parameter("ttc_fcw", p.ttc_fcw);
    p.ttc_partial = declare_parameter("ttc_partial", p.ttc_partial);
    p.ttc_full = declare_parameter("ttc_full", p.ttc_full);
    p.confirm_s = declare_parameter("confirm_s", p.confirm_s);
    p.release_s = declare_parameter("release_s", p.release_s);
    p.min_existence = declare_parameter("min_existence", p.min_existence);
    p.curved_path = declare_parameter("curved_path", p.curved_path);
    p.ignore_oncoming = declare_parameter("ignore_oncoming", p.ignore_oncoming);
    p.ego_front_x = declare_parameter("ego_front_x", p.ego_front_x);   // vehicle-specific (simulated vehicle)
    p.use_required_decel = declare_parameter("use_required_decel", p.use_required_decel);
    p.latency_s = declare_parameter("latency_s", p.latency_s);
    p.safety_gap = declare_parameter("safety_gap", p.safety_gap);
    p.req_fcw = declare_parameter("req_fcw", p.req_fcw);
    p.req_full = declare_parameter("req_full", p.req_full);
    p.req_release_factor = declare_parameter("req_release_factor", p.req_release_factor);
    p.use_path_uncertainty = declare_parameter("use_path_uncertainty", p.use_path_uncertainty);
    p.path_curv_unc = declare_parameter("path_curv_unc", p.path_curv_unc);
    p.decel_prebrake = declare_parameter("decel_prebrake", p.decel_prebrake);
    return p;
  }

  void onTracks(const TrackedObjectArray& m) {
    const double t = toSec(m.header.stamp);
    Twist tw{t, 0.0, 0.0};
    for (const auto& s : twists_)
      if (s.t <= t || &s == &twists_.front()) tw = s;
    const float v = static_cast<float>(tw.v), w = static_cast<float>(tw.w);
    std::vector<rcf::aeb::Target> targets;
    targets.reserve(m.objects.size());
    for (const auto& o : m.objects)
      targets.push_back({o.track_id, o.position.x, o.position.y, o.velocity.x, o.velocity.y, o.size.x, o.size.y,
                         static_cast<double>(o.existence_probability)});
    const auto prev = aeb_.state();
    const auto c = aeb_.step(t, v, w, targets, degraded_);

    AebCommand out;
    out.header = m.header;
    out.state = c.state;
    out.degraded = degraded_;
    out.target_track_id = c.target_id;
    out.time_to_collision = static_cast<float>(c.ttc);
    out.required_deceleration = static_cast<float>(c.required_decel);
    out.requested_deceleration = static_cast<float>(c.requested_decel);
    out.ego_speed = v;
    out.ego_yaw_rate = w;
    pub_->publish(out);

    ++frames_;
    ++per_state_[c.state];
    if (c.state != prev) {
      if (c.state == rcf::aeb::FCW && prev < rcf::aeb::FCW) ++fcw_events_;
      if (c.state >= rcf::aeb::PARTIAL_BRAKE && prev < rcf::aeb::PARTIAL_BRAKE) ++brake_events_;
      if (c.state >= rcf::aeb::FCW || prev >= rcf::aeb::FCW)
        RCLCPP_WARN(get_logger(), "%s -> %s  track %u  TTC %.2f s  a_req %.1f m/s^2  ego %.1f m/s", kNames[prev],
                    kNames[c.state], c.target_id, c.ttc, c.required_decel, static_cast<double>(v));
    }
  }

  rcf::aeb::Aeb aeb_;
  bool degraded_ = false;
  std::deque<Twist> twists_;
  std::size_t frames_ = 0, fcw_events_ = 0, brake_events_ = 0;
  std::array<std::size_t, 5> per_state_{};
  rclcpp::Publisher<AebCommand>::SharedPtr pub_;
  rclcpp::Subscription<TwistWithCovarianceStamped>::SharedPtr twist_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr degraded_sub_;
  rclcpp::Subscription<TrackedObjectArray>::SharedPtr tracks_sub_;
};

int main(int argc, char** argv) {
  // no exception may leave main (bugprone-exception-escape): report it and exit with an error code
  try {
    rclcpp::init(argc, argv);
    {
      auto node = std::make_shared<AebNode>();
      rclcpp::spin(node);
    }
    rclcpp::shutdown();
    return 0;
  } catch (const std::exception& e) {
    RCLCPP_FATAL(rclcpp::get_logger("aeb_node"), "%s", e.what());
  } catch (...) {
    RCLCPP_FATAL(rclcpp::get_logger("aeb_node"), "unknown exception");
  }
  return 1;
}
