// ROS 2 node: detections + ego twist -> tracked objects with existence probability and time-to-collision.
//
// Subscribes  /perception/objects       rcf_msgs/DetectedObjectArray (fusion_trt, base_link at camera time)
//             /ego/twist                geometry_msgs/TwistWithCovarianceStamped (ego_motion_node)
// Publishes   /perception/tracks        rcf_msgs/TrackedObjectArray (base_link at the detection time)
//             /tracker/ego_odometry     nav_msgs/Odometry, the dead-reckoned pose and twist used at each step
//                                       (lets the replay check rerun the Python reference on the same inputs)
//
// The tracker runs in the "odom" frame of a pose dead-reckoned from the ego twist (EgoOdometry, as the
// radar node), never a map pose. A frame waits up to `wait_for_odom_s` for twist samples covering its stamp;
// after that the last twist is extrapolated. Output = confirmed tracks updated within `output_max_misses`
// frames (0 = the "no_coast" configuration chosen on validation half A in Week 10).
#include <exception>

#include <rclcpp/rclcpp.hpp>

#include <geometry_msgs/msg/twist_with_covariance_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rcf_msgs/msg/detected_object_array.hpp>
#include <rcf_msgs/msg/tracked_object_array.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <string>
#include <vector>

#include "rcf_radar_preproc/odometry.hpp"
#include "rcf_tracker/frames.hpp"
#include "rcf_tracker/tracker.hpp"

using geometry_msgs::msg::TwistWithCovarianceStamped;
using rcf_msgs::msg::DetectedObjectArray;
using rcf_msgs::msg::TrackedObject;
using rcf_msgs::msg::TrackedObjectArray;

namespace {
double toSec(const builtin_interfaces::msg::Time& t) { return t.sec + 1e-9 * t.nanosec; }
}  // namespace

class TrackerNode : public rclcpp::Node {
 public:
  TrackerNode() : Node("tracker_node") {
    min_score_ = declare_parameter("min_score", 0.3);
    output_max_misses_ = static_cast<int>(declare_parameter("output_max_misses", 0));
    wait_s_ = declare_parameter("wait_for_odom_s", 0.1);
    ttc_.ego_front_x = declare_parameter("ego_front_x", 3.4);
    ttc_.corridor_half_width = declare_parameter("corridor_half_width", 1.0);

    tracks_pub_ = create_publisher<TrackedObjectArray>("/perception/tracks", rclcpp::QoS(10));
    odom_pub_ = create_publisher<nav_msgs::msg::Odometry>("/tracker/ego_odometry", rclcpp::QoS(10));
    twist_sub_ = create_subscription<TwistWithCovarianceStamped>(
        "/ego/twist", rclcpp::QoS(200), [this](const TwistWithCovarianceStamped::ConstSharedPtr& m) {
          const double t = toSec(m->header.stamp);
          odom_.add(t, m->twist.twist.linear.x, m->twist.twist.angular.z);
          twists_.push_back({t, m->twist.twist.linear.x, m->twist.twist.angular.z});
          while (twists_.size() > 2 && twists_.front().t < t - 2.0) twists_.pop_front();
          flush(false);
        });
    obj_sub_ = create_subscription<DetectedObjectArray>(
        "/perception/objects", rclcpp::QoS(20), [this](const DetectedObjectArray::ConstSharedPtr& m) {
          pending_.push_back({m, now()});
          flush(false);
        });
    timer_ = create_wall_timer(std::chrono::milliseconds(20), [this] { flush(true); });
    RCLCPP_INFO(get_logger(), "tracker_node: min_score %.2f, output_max_misses %d, wait_for_odom %.3f s",
                min_score_, output_max_misses_, wait_s_);
  }

  ~TrackerNode() override {
    if (step_us_.empty()) return;
    std::sort(step_us_.begin(), step_us_.end());
    const auto q = [this](double f) { return step_us_[static_cast<std::size_t>(f * static_cast<double>(step_us_.size() - 1))]; };
    std::printf("tracker_node: %zu frames, %zu confirmed track outputs, %zu extrapolated poses, "
                "step median %.0f us / p99 %.0f us / max %.0f us\n",
                step_us_.size(), outputs_, extrapolated_, q(0.5), q(0.99), step_us_.back());
    (void)std::fflush(stdout);
  }

 private:
  struct Twist {
    double t, v, w;
  };
  struct Pending {
    DetectedObjectArray::ConstSharedPtr msg;
    rclcpp::Time received;
  };

  // Process queued frames in arrival order once odometry covers their stamp (or they waited long enough).
  void flush(bool from_timer) {
    while (!pending_.empty()) {
      const double t = toSec(pending_.front().msg->header.stamp);
      const bool covered = !odom_.empty() && odom_.latestTime() >= t;
      const bool waited = (now() - pending_.front().received).seconds() >= wait_s_;
      if (!covered && !(waited && from_timer && !odom_.empty())) return;
      if (!covered) ++extrapolated_;
      process(*pending_.front().msg);
      pending_.pop_front();
    }
  }

  void process(const DetectedObjectArray& m) {
    const double t = toSec(m.header.stamp);
    const auto pose2d = odom_.poseAt(t);
    if (!pose2d) return;
    // the pose goes out as a quaternion; use the yaw recovered from it so the replay check sees exactly
    // the inputs the tracker used
    const double qz = std::sin(0.5 * pose2d->yaw), qw = std::cos(0.5 * pose2d->yaw);
    const rcf::track::EgoPose pose{pose2d->x, pose2d->y, 2.0 * std::atan2(qz, qw)};
    // ego twist for the time-to-collision: newest sample not after the stamp (else the oldest kept)
    Twist tw{t, 0.0, 0.0};
    for (const auto& s : twists_) {
      if (s.t <= t || &s == &twists_.front()) tw = s;
    }

    std::vector<rcf::track::Det> dets;
    dets.reserve(m.objects.size());
    for (const auto& o : m.objects) {
      if (o.score < min_score_) continue;
      rcf::track::Det d{o.position.x, o.position.y, o.velocity.x, o.velocity.y, static_cast<int>(o.classification),
                        static_cast<double>(o.score), static_cast<double>(o.position_covariance[0]),
                        static_cast<double>(o.velocity_covariance[0])};
      d.length = o.size.x;
      d.width = o.size.y;
      d.height = o.size.z;
      d.yaw = static_cast<double>(o.yaw);
      dets.push_back(rcf::track::detToWorld(d, pose));
    }
    const auto t0 = std::chrono::steady_clock::now();
    const auto& tracks = tracker_.step(t, dets);
    step_us_.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());

    TrackedObjectArray out;
    out.header = m.header;
    out.header.frame_id = "base_link";
    for (const auto& tr : tracks) {
      if (!tr.confirmed || tr.misses > output_max_misses_) continue;
      const auto o = rcf::track::trackToBase(tr, pose, tw.v, tw.w, ttc_);
      TrackedObject to;
      to.track_id = o.id;
      to.classification = static_cast<std::uint8_t>(o.cls);
      to.existence_probability = static_cast<float>(o.existence);
      to.confirmed = o.confirmed;
      to.position.x = o.x;
      to.position.y = o.y;
      to.yaw = static_cast<float>(o.yaw);
      to.size.x = o.length;
      to.size.y = o.width;
      to.size.z = o.height;
      to.velocity.x = o.vx;
      to.velocity.y = o.vy;
      to.yaw_rate = static_cast<float>(o.yaw_rate);
      for (int i = 0; i < 4; ++i) {
        to.position_covariance[static_cast<std::size_t>(i)] = static_cast<float>(o.pos_cov(i / 2, i % 2));
        to.velocity_covariance[static_cast<std::size_t>(i)] = static_cast<float>(o.vel_cov(i / 2, i % 2));
      }
      to.time_to_collision = static_cast<float>(o.ttc);
      to.age = static_cast<std::uint32_t>(o.age);
      out.objects.push_back(to);
    }
    outputs_ += out.objects.size();
    tracks_pub_->publish(out);

    nav_msgs::msg::Odometry od;
    od.header.stamp = m.header.stamp;
    od.header.frame_id = "odom";
    od.child_frame_id = "base_link";
    od.pose.pose.position.x = pose.x;
    od.pose.pose.position.y = pose.y;
    od.pose.pose.orientation.z = qz;
    od.pose.pose.orientation.w = qw;
    od.twist.twist.linear.x = tw.v;
    od.twist.twist.angular.z = tw.w;
    odom_pub_->publish(od);
  }

  double min_score_, wait_s_;
  int output_max_misses_;
  rcf::track::TtcParams ttc_;
  rcf::track::Tracker tracker_;
  rcf::radar::EgoOdometry odom_;
  std::deque<Twist> twists_;
  std::deque<Pending> pending_;
  std::vector<double> step_us_;
  std::size_t outputs_ = 0, extrapolated_ = 0;
  rclcpp::Publisher<TrackedObjectArray>::SharedPtr tracks_pub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
  rclcpp::Subscription<TwistWithCovarianceStamped>::SharedPtr twist_sub_;
  rclcpp::Subscription<DetectedObjectArray>::SharedPtr obj_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char** argv) {
  // no exception may leave main (bugprone-exception-escape): report it and exit with an error code
  try {
    rclcpp::init(argc, argv);
    {
      auto node = std::make_shared<TrackerNode>();
      rclcpp::spin(node);
    }
    rclcpp::shutdown();
    return 0;
  } catch (const std::exception& e) {
    RCLCPP_FATAL(rclcpp::get_logger("tracker_node"), "%s", e.what());
  } catch (...) {
    RCLCPP_FATAL(rclcpp::get_logger("tracker_node"), "unknown exception");
  }
  return 1;
}
