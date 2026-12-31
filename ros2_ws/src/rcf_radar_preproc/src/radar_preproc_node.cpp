// ROS 2 node: radar scans + ego twist -> accumulated, ego-motion and Doppler compensated radar cloud.
//
// Subscribes  /radar/front/points      sensor_msgs/PointCloud2  (fields x, y, z, rcs, vx_comp, vy_comp;
//                                                                radar frame)
//             /ego/twist               geometry_msgs/TwistWithCovarianceStamped (from ego_motion_node)
//             /tf, /tf_static          tf2_msgs/TFMessage: base_link -> radar_front gives the sensor mounting
//                                      (parameters mount_* are only the fallback until it is received)
//             /camera/front/camera_info sensor_msgs/CameraInfo (reference = camera: one output per image)
// Publishes   reference = camera (default; the fusion model's input contract):
//               /radar/front/features  sensor_msgs/PointCloud2  (base_link at the CAMERA time, stamped with it;
//                                       fields x, y, z, rcs, vx, vy, age, dyn_prop = training cache recipe,
//                                       rcf_radar_preproc/radar_features.hpp; causal scan selection)
//             reference = scan (legacy, Week 8):
//               /radar/front/accumulated sensor_msgs/PointCloud2 (base_link at the newest scan's time;
//                                       fields x, y, z, rcs, vx, vy, age)
// Camera silent (Step 76d, ADR-0025): with reference = camera and no camera_info for camera_timeout_s, every new
// scan gets a feature cloud referenced to its own time (same topic, same recipe), so the radar-only fallback
// keeps detecting while the camera stream is down; no image will ever pair with these stamps.
// Measured cost of the legacy reference for the model (tools/eval/radar_skew.py): -1.96 mAP pt, and its
// missing dyn_prop -0.49 pt / VRU recall -1.4 pt.
//
// Older scans are moved with poses dead-reckoned from the ego twist (EgoOdometry), never with map poses:
// that is what a vehicle has. A scan waits up to `wait_for_odom_s` for twist samples covering its time
// (the ego node adds a 20 ms reorder delay); after that the last twist is extrapolated.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Geometry>
#include <geometry_msgs/msg/twist_with_covariance_stamped.hpp>
#include <tf2_msgs/msg/tf_message.hpp>
#include <exception>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>

#include <sensor_msgs/msg/camera_info.hpp>

#include "rcf_radar_preproc/odometry.hpp"
#include "rcf_radar_preproc/radar_features.hpp"
#include "rcf_radar_preproc/scan_accumulator.hpp"

using geometry_msgs::msg::TwistWithCovarianceStamped;
using sensor_msgs::msg::PointCloud2;
using sensor_msgs::msg::PointField;

namespace {

double toSec(const builtin_interfaces::msg::Time& t) {
  return static_cast<double>(t.sec) + static_cast<double>(t.nanosec) * 1e-9;
}

std::int64_t toUs(const builtin_interfaces::msg::Time& t) {
  return static_cast<std::int64_t>(t.sec) * 1000000 + static_cast<std::int64_t>(t.nanosec / 1000);
}

builtin_interfaces::msg::Time fromUs(std::int64_t us) {
  builtin_interfaces::msg::Time t;
  t.sec = static_cast<int32_t>(us / 1000000);
  t.nanosec = static_cast<uint32_t>((us % 1000000) * 1000);
  return t;
}

}  // namespace

class RadarPreprocNode : public rclcpp::Node {
 public:
  explicit RadarPreprocNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions())
      : Node("radar_preproc", options), acc_(mount(), 5, 0.5) {
    const int max_scans = static_cast<int>(declare_parameter("max_scans", 5));
    const double max_age_s = declare_parameter("max_age_s", 0.5);
    wait_s_ = declare_parameter("wait_for_odom_s", 0.1);
    radar_frame_ = declare_parameter("radar_frame", std::string("radar_front"));
    use_tf_mount_ = declare_parameter("use_tf_mount", true);
    camera_ref_ = declare_parameter("reference", std::string("camera")) == "camera";
    camera_timeout_s_ = declare_parameter("camera_timeout_s", 0.25);
    max_scans_ = max_scans;
    max_age_s_ = max_age_s;
    acc_ = rcf::radar::ScanAccumulator(mount(), max_scans, max_age_s);

    if (camera_ref_) {
      feat_pub_ = create_publisher<PointCloud2>("/radar/front/features", rclcpp::QoS(10));
      cam_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>(
          "/camera/front/camera_info", rclcpp::SensorDataQoS().keep_last(20),
          [this](const sensor_msgs::msg::CameraInfo::ConstSharedPtr& m) {
            pending_cam_.push_back({toUs(m->header.stamp), std::chrono::steady_clock::now()});
            last_cam_ = std::chrono::steady_clock::now();
            processPending();
          });
    }
    pub_ = create_publisher<PointCloud2>("/radar/front/accumulated", rclcpp::QoS(10));
    twist_sub_ = create_subscription<TwistWithCovarianceStamped>(
        "/ego/twist", rclcpp::QoS(200), [this](const TwistWithCovarianceStamped::ConstSharedPtr& m) {
          odom_.add(toSec(m->header.stamp), m->twist.twist.linear.x, m->twist.twist.angular.z);
          processPending();
        });
    radar_sub_ = create_subscription<PointCloud2>(
        "/radar/front/points", rclcpp::SensorDataQoS().keep_last(20),
        [this](const PointCloud2::ConstSharedPtr& m) { onRadar(*m); });
    if (use_tf_mount_) {
      auto on_tf = [this](const tf2_msgs::msg::TFMessage::ConstSharedPtr& m) { onTf(*m); };
      tf_sub_ = create_subscription<tf2_msgs::msg::TFMessage>("/tf", rclcpp::QoS(100), on_tf);
      tf_static_sub_ = create_subscription<tf2_msgs::msg::TFMessage>(
          "/tf_static", rclcpp::QoS(10).transient_local(), on_tf);
    }
    poll_timer_ = create_wall_timer(std::chrono::milliseconds(20), [this] { processPending(); });
    stats_timer_ = create_wall_timer(std::chrono::seconds(5), [this] { logStats(); });
    RCLCPP_INFO(get_logger(), "radar_preproc: reference %s, up to %d scans within %.2f s, mount (%.2f, %.2f, %.2f) m yaw %.3f rad",
                camera_ref_ ? "camera (/radar/front/features)" : "newest scan (/radar/front/accumulated)",
                max_scans, max_age_s, mount_xyz_[0], mount_xyz_[1], mount_xyz_[2], mount_yaw_);
  }

  ~RadarPreprocNode() override {
    logged_ = 0;
    logStats();
  }

 private:
  Eigen::Matrix4d mount() {
    if (!mount_declared_) {
      mount_xyz_[0] = declare_parameter("mount_x", 3.412);   // nuScenes RADAR_FRONT
      mount_xyz_[1] = declare_parameter("mount_y", 0.0);
      mount_xyz_[2] = declare_parameter("mount_z", 0.5);
      mount_yaw_ = declare_parameter("mount_yaw", 0.0);
      mount_declared_ = true;
    }
    Eigen::Matrix4d m = Eigen::Matrix4d::Identity();
    m(0, 0) = std::cos(mount_yaw_);
    m(0, 1) = -std::sin(mount_yaw_);
    m(1, 0) = std::sin(mount_yaw_);
    m(1, 1) = std::cos(mount_yaw_);
    m(0, 3) = mount_xyz_[0];
    m(1, 3) = mount_xyz_[1];
    m(2, 3) = mount_xyz_[2];
    return m;
  }

  void onTf(const tf2_msgs::msg::TFMessage& msg) {
    for (const auto& tr : msg.transforms) {
      if (tr.header.frame_id != "base_link" || tr.child_frame_id != radar_frame_) continue;
      const auto& q = tr.transform.rotation;
      const auto& p = tr.transform.translation;
      Eigen::Matrix4d m = Eigen::Matrix4d::Identity();
      m.topLeftCorner<3, 3>() = Eigen::Quaterniond(q.w, q.x, q.y, q.z).normalized().toRotationMatrix();
      m.topRightCorner<3, 1>() = Eigen::Vector3d(p.x, p.y, p.z);
      if (mount_from_tf_ && (m - acc_.mount()).cwiseAbs().maxCoeff() < 1e-9) return;   // unchanged
      acc_.setMount(m);
      buffer_.clear();   // scans measured with another calibration must not be mixed
      const double yaw = std::atan2(m(1, 0), m(0, 0));
      RCLCPP_INFO(get_logger(), "%s mounting from /tf: (%.3f, %.3f, %.3f) m, yaw %.4f rad (%.2f deg)",
                  mount_from_tf_ ? "updated" : "using", p.x, p.y, p.z, yaw, yaw * 180.0 / M_PI);
      mount_from_tf_ = true;
    }
  }

  void onRadar(const PointCloud2& msg) {
    rcf::radar::ScanInput s;
    s.timestamp_us = toUs(msg.header.stamp);
    const Eigen::Index n = static_cast<Eigen::Index>(msg.width) * static_cast<Eigen::Index>(msg.height);
    s.xyz.resize(n, 3);
    s.vx_comp.resize(n);
    s.vy_comp.resize(n);
    s.rcs.resize(n);
    Eigen::VectorXd dyn = Eigen::VectorXd::Zero(n);
    try {
      sensor_msgs::PointCloud2ConstIterator<float> x(msg, "x"), y(msg, "y"), z(msg, "z"), rcs(msg, "rcs"),
          vx(msg, "vx_comp"), vy(msg, "vy_comp");
      for (Eigen::Index i = 0; i < n; ++i, ++x, ++y, ++z, ++rcs, ++vx, ++vy) {
        s.xyz.row(i) << *x, *y, *z;
        s.rcs(i) = *rcs;
        s.vx_comp(i) = *vx;
        s.vy_comp(i) = *vy;
      }
    } catch (const std::exception& e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "radar cloud without expected fields: %s", e.what());
      return;
    }
    bool has_dyn = false;
    for (const auto& f : msg.fields) has_dyn = has_dyn || f.name == "dyn_prop";
    if (has_dyn && n > 0) {
      sensor_msgs::PointCloud2ConstIterator<float> d(msg, "dyn_prop");
      for (Eigen::Index i = 0; i < n; ++i, ++d) dyn(i) = *d;
    } else if (camera_ref_ && n > 0) {
      ++no_dynprop_;   // the model needs it (missing: VRU recall -1.4 pt); zeros are used, counted in the stats
    }
    ++scans_in_;
    if (camera_ref_) {
      rcf::radar::FeatureScan f;
      f.timestamp_us = s.timestamp_us;
      f.xyz = s.xyz;
      f.rcs = s.rcs;
      f.vx_comp = s.vx_comp;
      f.vy_comp = s.vy_comp;
      f.dyn_prop = dyn;
      buffer_.push_front(std::move(f));   // newest first (arrival order = time order on one sensor)
      while (buffer_.size() > static_cast<std::size_t>(max_scans_) + 4) buffer_.pop_back();
      const auto now = std::chrono::steady_clock::now();
      if (last_cam_ != std::chrono::steady_clock::time_point{} &&
          now - last_cam_ > std::chrono::duration<double>(camera_timeout_s_)) {
        pending_cam_.push_back({s.timestamp_us, now});   // camera silent: reference this scan's own time
        ++scan_ref_;
      }
      processPending();
      return;
    }
    pending_.push_back({std::move(s), std::chrono::steady_clock::now()});
    processPending();
  }

  void processPending() {
    if (camera_ref_) {
      processCameras();
      return;
    }
    while (!pending_.empty()) {
      auto& front = pending_.front();
      const double t = static_cast<double>(front.scan.timestamp_us) * 1e-6;
      const bool covered = !odom_.empty() && odom_.latestTime() >= t;
      const bool timed_out = std::chrono::steady_clock::now() - front.arrival >
                             std::chrono::duration<double>(wait_s_);
      if (!covered && !timed_out) break;
      if (!covered) ++extrapolated_;
      const auto t0 = std::chrono::steady_clock::now();
      const auto out = acc_.addScan(std::move(front.scan), odom_);
      pending_.pop_front();
      if (!out) {
        ++no_pose_;
        continue;
      }
      publish(*out);
      const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
      ++scans_out_;
      points_out_ += static_cast<std::size_t>(out->xyz.rows());
      sum_us_ += us;
      max_us_ = std::max(max_us_, us);
    }
  }

  // One feature cloud per camera image, once odometry covers the image time (or after wait_for_odom_s).
  void processCameras() {
    while (!pending_cam_.empty()) {
      const auto& cam = pending_cam_.front();
      const double t = static_cast<double>(cam.t_us) * 1e-6;
      const bool covered = !odom_.empty() && odom_.latestTime() >= t;
      const bool timed_out = std::chrono::steady_clock::now() - cam.arrival > std::chrono::duration<double>(wait_s_);
      if (!covered && !timed_out) break;
      if (!covered) ++extrapolated_;
      const auto t0 = std::chrono::steady_clock::now();
      const auto pose_ref = odom_.poseAt(t);
      const std::int64_t t_cam = cam.t_us;
      pending_cam_.pop_front();
      if (!pose_ref) {
        ++no_pose_;
        continue;
      }
      std::vector<std::int64_t> ts;
      for (const auto& b : buffer_) ts.push_back(b.timestamp_us);
      std::vector<rcf::radar::FeatureScan> chosen;
      for (std::size_t i : rcf::radar::selectCausal(ts, t_cam, max_scans_)) {
        const auto& b = buffer_[i];
        if (static_cast<double>(t_cam - b.timestamp_us) * 1e-6 > max_age_s_) break;
        const auto p = odom_.poseAt(static_cast<double>(b.timestamp_us) * 1e-6);
        if (!p) break;   // before the first twist: this and older scans cannot be placed
        rcf::radar::FeatureScan f = b;
        f.ego_from_radar = acc_.mount();
        f.world_from_ego = rcf::radar::EgoOdometry::toMatrix(*p);
        chosen.push_back(std::move(f));
      }
      const rcf::radar::RadarFeatures feat =
          rcf::radar::buildFeatures(chosen, rcf::radar::EgoOdometry::toMatrix(*pose_ref), t_cam);
      publishFeatures(feat, t_cam);
      const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
      ++scans_out_;
      points_out_ += static_cast<std::size_t>(feat.rows());
      sum_us_ += us;
      max_us_ = std::max(max_us_, us);
    }
  }

  void publishFeatures(const rcf::radar::RadarFeatures& f, std::int64_t t_us) {
    PointCloud2 pc;
    pc.header.stamp = fromUs(t_us);
    pc.header.frame_id = "base_link";
    pc.height = 1;
    sensor_msgs::PointCloud2Modifier mod(pc);
    mod.setPointCloud2Fields(8, "x", 1, PointField::FLOAT32, "y", 1, PointField::FLOAT32, "z", 1,
                             PointField::FLOAT32, "rcs", 1, PointField::FLOAT32, "vx", 1, PointField::FLOAT32,
                             "vy", 1, PointField::FLOAT32, "age", 1, PointField::FLOAT32, "dyn_prop", 1,
                             PointField::FLOAT32);
    mod.resize(static_cast<std::size_t>(f.rows()));
    sensor_msgs::PointCloud2Iterator<float> it(pc, "x");   // 8 consecutive float32 fields per point
    for (Eigen::Index i = 0; i < f.rows(); ++i, ++it) {
      for (int j = 0; j < 8; ++j) (&it[0])[j] = static_cast<float>(f(i, j));
    }
    feat_pub_->publish(pc);
  }

  void publish(const rcf::radar::AccumulatedOutput& o) {
    PointCloud2 pc;
    pc.header.stamp = fromUs(o.timestamp_us);
    pc.header.frame_id = "base_link";
    pc.height = 1;
    sensor_msgs::PointCloud2Modifier mod(pc);
    mod.setPointCloud2Fields(7, "x", 1, PointField::FLOAT32, "y", 1, PointField::FLOAT32, "z", 1,
                             PointField::FLOAT32, "rcs", 1, PointField::FLOAT32, "vx", 1, PointField::FLOAT32,
                             "vy", 1, PointField::FLOAT32, "age", 1, PointField::FLOAT32);
    mod.resize(static_cast<std::size_t>(o.xyz.rows()));
    sensor_msgs::PointCloud2Iterator<float> x(pc, "x"), y(pc, "y"), z(pc, "z"), rcs(pc, "rcs"), vx(pc, "vx"),
        vy(pc, "vy"), age(pc, "age");
    for (Eigen::Index i = 0; i < o.xyz.rows(); ++i, ++x, ++y, ++z, ++rcs, ++vx, ++vy, ++age) {
      *x = static_cast<float>(o.xyz(i, 0));
      *y = static_cast<float>(o.xyz(i, 1));
      *z = static_cast<float>(o.xyz(i, 2));
      *rcs = static_cast<float>(o.rcs(i));
      *vx = static_cast<float>(o.v_ego(i, 0));
      *vy = static_cast<float>(o.v_ego(i, 1));
      *age = static_cast<float>(o.age_s(i));
    }
    pub_->publish(pc);
  }

  void logStats() {
    if (scans_in_ == 0 || scans_in_ == logged_) return;
    logged_ = scans_in_;
    RCLCPP_INFO(get_logger(),
                "scans in %zu, clouds out %zu (%.0f points/cloud; %zu referenced to the scan while the camera was silent), extrapolated %zu, no pose %zu, scans without dyn_prop %zu, mount from %s; "
                "processing mean %.1f us, max %.1f us",
                scans_in_, scans_out_, scans_out_ ? static_cast<double>(points_out_) / static_cast<double>(scans_out_) : 0.0, scan_ref_,
                extrapolated_, no_pose_, no_dynprop_, mount_from_tf_ ? "/tf" : "parameters", scans_out_ ? sum_us_ / static_cast<double>(scans_out_) : 0.0, max_us_);
  }

  struct PendingCam {
    std::int64_t t_us;
    std::chrono::steady_clock::time_point arrival;
  };

  struct Pending {
    rcf::radar::ScanInput scan;
    std::chrono::steady_clock::time_point arrival;
  };

  bool mount_declared_ = false, use_tf_mount_ = true, mount_from_tf_ = false;
  std::string radar_frame_ = "radar_front";
  rclcpp::Subscription<tf2_msgs::msg::TFMessage>::SharedPtr tf_sub_, tf_static_sub_;
  double mount_xyz_[3] = {0, 0, 0};
  double mount_yaw_ = 0.0;
  double wait_s_ = 0.1;
  rcf::radar::EgoOdometry odom_;
  rcf::radar::ScanAccumulator acc_;
  std::deque<Pending> pending_;
  bool camera_ref_ = true;
  int max_scans_ = 5;
  double max_age_s_ = 0.5;
  std::deque<rcf::radar::FeatureScan> buffer_;   // radar scans, newest first (camera reference)
  std::deque<PendingCam> pending_cam_;
  std::chrono::steady_clock::time_point last_cam_{};
  double camera_timeout_s_ = 0.25;
  std::size_t scan_ref_ = 0;
  rclcpp::Publisher<PointCloud2>::SharedPtr feat_pub_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr cam_sub_;
  std::size_t no_dynprop_ = 0;
  rclcpp::Publisher<PointCloud2>::SharedPtr pub_;
  rclcpp::Subscription<TwistWithCovarianceStamped>::SharedPtr twist_sub_;
  rclcpp::Subscription<PointCloud2>::SharedPtr radar_sub_;
  rclcpp::TimerBase::SharedPtr poll_timer_, stats_timer_;
  std::size_t scans_in_ = 0, scans_out_ = 0, points_out_ = 0, extrapolated_ = 0, no_pose_ = 0, logged_ = 0;
  double sum_us_ = 0.0, max_us_ = 0.0;
};

int main(int argc, char** argv) {
  // no exception may leave main (bugprone-exception-escape): report it and exit with an error code
  try {
    rclcpp::init(argc, argv);
    {
      auto node = std::make_shared<RadarPreprocNode>();
      rclcpp::spin(node);
    }
    rclcpp::shutdown();
    return 0;
  } catch (const std::exception& e) {
    RCLCPP_FATAL(rclcpp::get_logger("radar_preproc_node"), "%s", e.what());
  } catch (...) {
    RCLCPP_FATAL(rclcpp::get_logger("radar_preproc_node"), "unknown exception");
  }
  return 1;
}
