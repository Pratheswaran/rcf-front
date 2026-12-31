// ROS 2 node: sensor health monitor and perception mode (C++ port of rcf.monitor, ADR-0011).
//
// Subscribes  /camera/front/image/compressed   sensor_msgs/CompressedImage (raw camera, not the perception output:
//                                              freedom from interference with the monitored chain)
//             /radar/front/features            sensor_msgs/PointCloud2 from radar_preproc (one per image, image stamp)
//             /radar/front/points              raw radar scans: arrival only (radar stream watchdog)
//             /ego/twist                       geometry_msgs/TwistWithCovarianceStamped: speed for the blockage
//                                              check (ADR-0023; latest value at processing time, published)
//                                              and the ODD / input checks of REQ_SYS_016: speed above 70 km/h
//                                              or no twist for ego_timeout_s -> UNAVAILABLE at once
// Publishes   /safety/health                   rcf_msgs/SensorHealth per frame (and per watchdog period)
//             /safety/degraded                 std_msgs/Bool, true whenever the active mode is not NOMINAL
//                                              (AEB demo: new escalations capped at FCW, REQ_SYS_015)
//             /diagnostics                     diagnostic_msgs/DiagnosticArray (OK / WARN / ERROR by mode)
//
// The image is decoded with libjpeg's scaled decode at 1/decode_scale (default 2: 800x450, as Pillow's Image.draft;
// Step 75: 4.5 instead of 11.9 ms per frame, 1 of 3,000 keyframe decisions changed) and resized Pillow-exact
// (antialiased) to 800x448; decode_scale 1 = the full decode fusion_trt uses. Image and radar features are paired by exact stamp;
// an image whose features have not arrived within radar_wait_s counts as radar lost. A frame whose block-grey
// grid changed by less than cam_frozen_change against the previous frame is frozen (counts as camera lost).
// Stream watchdogs (Step 66, thresholds from tools/eval/stream_timing_study.py): no camera frame for
// camera_timeout_s, or no raw radar scan for radar_timeout_s (0.25 s each: 3 nominal periods; longest normal
// nuScenes gaps 0.30 s camera, 2 of 197,465 above 0.25 s, and 0.23 s radar) puts that sensor in fallback at once.
// The camera watchdog repeats every camera_timeout_s while the camera is silent; the radar watchdog publishes
// once when it fires and then marks every frame until a scan arrives. Raise camera_timeout_s for 2 Hz
// keyframe-only recordings.
#include <exception>

#include <rclcpp/rclcpp.hpp>

#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <geometry_msgs/msg/twist_with_covariance_stamped.hpp>
#include <rcf_msgs/msg/radar_health.hpp>
#include <rcf_msgs/msg/sensor_health.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/bool.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "rcf_fusion_trt/image_preproc.hpp"
#include "rcf_fusion_trt/jpeg_decode.hpp"
#include "rcf_safety_monitor/monitor.hpp"

using sensor_msgs::msg::CompressedImage;
using sensor_msgs::msg::PointCloud2;
using Clock = std::chrono::steady_clock;
namespace mon = rcf::monitor;

namespace {
constexpr int kW = 800, kH = 448;
// pairing key in microseconds, as fusion_trt: radar_preproc stamps the features with the image time in us
std::int64_t toUs(const builtin_interfaces::msg::Time& t) {
  return static_cast<std::int64_t>(t.sec) * 1000000LL + static_cast<std::int64_t>(t.nanosec) / 1000;
}
}  // namespace

class MonitorNode : public rclcpp::Node {
 public:
  MonitorNode() : Node("safety_monitor") {
    thr_.cam_lost_std = declare_parameter("cam_lost_std", thr_.cam_lost_std);
    thr_.cam_featureless_frac = declare_parameter("cam_featureless_frac", thr_.cam_featureless_frac);
    thr_.cam_tile_std = declare_parameter("cam_tile_std", thr_.cam_tile_std);
    thr_.cam_dark_frac = declare_parameter("cam_dark_frac", thr_.cam_dark_frac);
    thr_.cam_saturated_frac = declare_parameter("cam_saturated_frac", thr_.cam_saturated_frac);
    thr_.cam_sharpness = declare_parameter("cam_sharpness", thr_.cam_sharpness);
    thr_.radar_lost_points = static_cast<int>(declare_parameter("radar_lost_points", static_cast<int64_t>(thr_.radar_lost_points)));
    const auto sha = declare_parameter("thresholds_source_sha256", std::string("defaults (no parameter file)"));
    sm_ = mon::ModeStateMachine(static_cast<int>(declare_parameter("enter_frames", static_cast<int64_t>(2))),
                                static_cast<int>(declare_parameter("exit_frames", static_cast<int64_t>(5))));
    thr_.cam_frozen_change = declare_parameter("cam_frozen_change", thr_.cam_frozen_change);
    thr_.cam_stuck_change = declare_parameter("cam_stuck_change", thr_.cam_stuck_change);
    thr_.cam_stuck_share = declare_parameter("cam_stuck_share", thr_.cam_stuck_share);
    thr_.cam_stuck_persist_s = declare_parameter("cam_stuck_persist_s", thr_.cam_stuck_persist_s);
    thr_.cam_stuck_lag_s = declare_parameter("cam_stuck_lag_s", thr_.cam_stuck_lag_s);
    thr_.cam_stuck_min_speed = declare_parameter("cam_stuck_min_speed", thr_.cam_stuck_min_speed);
    thr_.cam_info_dark = declare_parameter("cam_info_dark", thr_.cam_info_dark);
    thr_.cam_info_bright = declare_parameter("cam_info_bright", thr_.cam_info_bright);
    thr_.odd_max_speed = declare_parameter("odd_max_speed", thr_.odd_max_speed);
    thr_.odd_speed_hysteresis = declare_parameter("odd_speed_hysteresis", thr_.odd_speed_hysteresis);
    thr_.ego_timeout_s = declare_parameter("ego_timeout_s", thr_.ego_timeout_s);
    tb_ = mon::TemporalBlockage(thr_);
    odd_ = mon::OddCheck(thr_);
    radar_wait_s_ = declare_parameter("radar_wait_s", 0.2);
    decode_scale_ = static_cast<int>(declare_parameter("decode_scale", static_cast<int64_t>(2)));
    camera_timeout_s_ = declare_parameter("camera_timeout_s", 0.25);
    radar_timeout_s_ = declare_parameter("radar_timeout_s", 0.25);

    health_pub_ = create_publisher<rcf_msgs::msg::SensorHealth>("/safety/health", rclcpp::QoS(20));
    degraded_pub_ = create_publisher<std_msgs::msg::Bool>("/safety/degraded", rclcpp::QoS(10));
    diag_pub_ = create_publisher<diagnostic_msgs::msg::DiagnosticArray>("/diagnostics", rclcpp::QoS(10));
    img_sub_ = create_subscription<CompressedImage>(
        "/camera/front/image/compressed", rclcpp::QoS(10), [this](const CompressedImage::ConstSharedPtr& m) {
          images_[toUs(m->header.stamp)] = {m, Clock::now()};
          last_image_ = Clock::now();
          tryProcess(false);
        });
    radar_sub_ = create_subscription<PointCloud2>(
        "/radar/front/features", rclcpp::QoS(10), [this](const PointCloud2::ConstSharedPtr& m) {
          radar_[toUs(m->header.stamp)] = static_cast<int>(m->width * m->height);
          tryProcess(false);
        });
    scan_sub_ = create_subscription<PointCloud2>(
        "/radar/front/points", rclcpp::QoS(10), [this](const PointCloud2::ConstSharedPtr& /*scan*/) {
          last_scan_ = Clock::now();
          radar_stream_lost_ = false;
        });
    // REQ_SYS_008 (v1.1): CAN vs radar ego-speed consistency from radar_health_node; INCONSISTENT -> DEGRADED.
    // Missing messages are not evidence of inconsistency (the flag keeps its last value).
    rh_sub_ = create_subscription<rcf_msgs::msg::RadarHealth>(
        "/ego/radar_health", rclcpp::QoS(50), [this](const rcf_msgs::msg::RadarHealth::ConstSharedPtr& m) {
          ego_inconsistent_ = m->consistency == rcf_msgs::msg::RadarHealth::INCONSISTENT;
        });
    twist_sub_ = create_subscription<geometry_msgs::msg::TwistWithCovarianceStamped>(
        "/ego/twist", rclcpp::QoS(50),
        [this](const geometry_msgs::msg::TwistWithCovarianceStamped::ConstSharedPtr& m) {
          speed_ = m->twist.twist.linear.x;
          last_twist_ = Clock::now();
          ego_lost_ = false;   // the next frame decides the mode again (recovery hold as from any fallback)
        });
    timer_ = create_wall_timer(std::chrono::milliseconds(20), [this] {
      tryProcess(true);
      egoWatchdog();
      radarWatchdog();
      watchdog();
    });
    RCLCPP_INFO(get_logger(), "safety_monitor: thresholds %s; blur if sharpness < %.1f, dark > %.3f, saturated > %.3f, "
                "featureless > %.3f, frozen if change < %.2f; radar wait %.2f s, camera timeout %.2f s, radar timeout %.2f s",
                sha.c_str(), thr_.cam_sharpness, thr_.cam_dark_frac, thr_.cam_saturated_frac, thr_.cam_featureless_frac,
                thr_.cam_frozen_change, radar_wait_s_, camera_timeout_s_, radar_timeout_s_);
  }

  ~MonitorNode() override {
    if (proc_ms_.empty()) return;
    std::sort(proc_ms_.begin(), proc_ms_.end());
    const auto q = [this](double f) { return proc_ms_[static_cast<size_t>(f * static_cast<double>(proc_ms_.size() - 1))]; };
    std::printf("safety_monitor: %zu frames (%zu without radar features, %zu frozen, %zu blocked), %zu camera / %zu radar watchdog steps; active modes "
                "NOMINAL %zu, DEGRADED %zu, FALLBACK_RADAR %zu, FALLBACK_CAMERA %zu, UNAVAILABLE %zu; "
                "processing median %.2f ms / p99 %.2f ms\n",
                proc_ms_.size(), no_radar_, frozen_, blocked_, watchdog_steps_, radar_watchdog_steps_, per_mode_[0], per_mode_[1], per_mode_[2], per_mode_[3],
                per_mode_[4], q(0.5), q(0.99));
    (void)std::fflush(stdout);
  }

 private:
  struct TimedImage {
    CompressedImage::ConstSharedPtr msg;
    Clock::time_point arrival;
  };

  // Oldest image first: process when its radar features are there, or after radar_wait_s without them.
  void tryProcess(bool from_timer) {
    while (!images_.empty()) {
      const auto it = images_.begin();
      const auto r = radar_.find(it->first);
      int points = 0;
      if (r != radar_.end()) {
        points = r->second;
        radar_.erase(r);
      } else if (!(from_timer && Clock::now() - it->second.arrival > std::chrono::duration<double>(radar_wait_s_))) {
        return;
      } else {
        ++no_radar_;
      }
      process(*it->second.msg, points);
      images_.erase(it);
    }
    while (!radar_.empty() && radar_.size() > 50) radar_.erase(radar_.begin());   // features without an image
  }

  void process(const CompressedImage& img, int radar_points) {
    const auto t0 = Clock::now();
    mon::Assessment a{};
    double change = std::numeric_limits<double>::infinity();
    bool frozen = false;
    const double t_s = static_cast<double>(static_cast<std::int64_t>(img.header.stamp.sec) * 1000000000LL +
                                           static_cast<std::int64_t>(img.header.stamp.nanosec)) * 1e-9;
    const double speed = speed_;
    try {
      const auto full = jpeg_.decode(img.data.data(), img.data.size(), decode_scale_);
      const auto small = rcf_fusion_trt::resizeBilinearAA(full, kW, kH);
      change = fc_.update(small.rgb.data(), kW, kH);
      frozen = change < thr_.cam_frozen_change;
      frozen_ += frozen;
      const bool blocked = tb_.update(t_s, small.rgb.data(), kW, kH, speed);
      blocked_ += blocked;
      a = mon::assess(small.rgb.data(), kW, kH, radar_points, thr_, frozen, radar_stream_lost_, blocked,
                      ego_inconsistent_);
    } catch (const std::exception& e) {   // corrupt frame = no usable image
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "undecodable camera frame: %s", e.what());
      fc_.reset();
      a = mon::assess(nullptr, kW, kH, radar_points, thr_, false, radar_stream_lost_, false, ego_inconsistent_);
    }
    odd_.update(speed);
    const mon::Mode active = sm_.step(a.camera_lost, a.radar_lost, a.mode, false, radar_stream_lost_, unavailable());
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    proc_ms_.push_back(ms);
    last_ = a;
    publish(img.header.stamp, rcf_msgs::msg::SensorHealth::SOURCE_FRAME, active, a, ms, false, frozen, change,
            tb_.share(), speed);
  }

  // Raw radar scans stopped: radar lost at once (published now, not at the next camera frame)
  void radarWatchdog() {
    if (last_scan_ == Clock::time_point{} || radar_stream_lost_) return;
    if (Clock::now() - last_scan_ < std::chrono::duration<double>(radar_timeout_s_)) return;
    radar_stream_lost_ = true;
    ++radar_watchdog_steps_;
    mon::Assessment a = last_;   // camera state of the latest frame, radar lost
    a.radar_lost = true;
    a.radar_points = -1;
    a.mode = a.camera_lost ? mon::UNAVAILABLE : mon::FALLBACK_CAMERA;
    const mon::Mode active = sm_.step(a.camera_lost, true, a.mode, false, true, unavailable());
    publish(this->now(), rcf_msgs::msg::SensorHealth::SOURCE_WATCHDOG, active, a, 0.0, false, false,
            std::numeric_limits<double>::infinity());
  }

  bool unavailable() const { return ego_lost_ || odd_.over(); }

  // No ego twist for ego_timeout_s: function unavailable at once (REQ_SYS_016), published now
  void egoWatchdog() {
    if (last_twist_ == Clock::time_point{} || ego_lost_) return;
    if (Clock::now() - last_twist_ < std::chrono::duration<double>(thr_.ego_timeout_s)) return;
    ego_lost_ = true;
    ++ego_watchdog_steps_;
    const mon::Assessment a = last_;
    const mon::Mode active = sm_.step(a.camera_lost, a.radar_lost, a.mode, false, radar_stream_lost_, true);
    publish(this->now(), rcf_msgs::msg::SensorHealth::SOURCE_WATCHDOG, active, a, 0.0, false, false,
            std::numeric_limits<double>::infinity());
  }

  void watchdog() {
    if (last_image_ == Clock::time_point{}) return;   // not started yet
    const auto now = Clock::now();
    if (now - last_image_ < std::chrono::duration<double>(camera_timeout_s_)) return;
    if (last_watchdog_ != Clock::time_point{} && now - last_watchdog_ < std::chrono::duration<double>(camera_timeout_s_)) return;
    last_watchdog_ = now;
    ++watchdog_steps_;
    fc_.reset();
    // no image: camera lost at once; radar judged by its own stream (no features exist without images)
    mon::Assessment a{};
    a.camera_lost = true;
    a.radar_lost = radar_stream_lost_;
    a.radar_points = -1;
    a.mode = a.radar_lost ? mon::UNAVAILABLE : mon::FALLBACK_RADAR;
    last_ = a;
    const mon::Mode active = sm_.step(true, a.radar_lost, a.mode, true, radar_stream_lost_, unavailable());
    publish(this->now(), rcf_msgs::msg::SensorHealth::SOURCE_WATCHDOG, active, a, 0.0, true, false,
            std::numeric_limits<double>::infinity());
  }

  void publish(const builtin_interfaces::msg::Time& stamp, std::uint8_t source, mon::Mode active,
               const mon::Assessment& a, double ms, bool camera_stream_lost, bool frozen, double change,
               double stuck_share = std::numeric_limits<double>::quiet_NaN(),
               double speed = std::numeric_limits<double>::quiet_NaN()) {
    rcf_msgs::msg::SensorHealth h;
    h.header.stamp = stamp;
    h.header.frame_id = "base_link";
    h.source = source;
    h.mode = active;
    h.frame_mode = a.mode;
    h.camera_lost = a.camera_lost;
    h.radar_lost = a.radar_lost;
    h.reasons = a.reasons;
    h.cam_std = a.camera.std;
    h.cam_mean = a.camera.mean;
    h.cam_dark_frac = a.camera.dark_frac;
    h.cam_saturated_frac = a.camera.saturated_frac;
    h.cam_featureless_frac = a.camera.featureless_frac;
    h.cam_sharpness = a.camera.sharpness;
    h.radar_points = a.radar_points;
    h.camera_stream_lost = camera_stream_lost;
    h.radar_stream_lost = radar_stream_lost_;
    h.camera_frozen = frozen;
    h.cam_change = change;
    h.cam_stuck_share = stuck_share;
    h.ego_speed = speed;
    h.ego_motion_lost = ego_lost_;
    h.over_speed = odd_.over();
    h.ego_inconsistent = ego_inconsistent_;
    h.processing_ms = static_cast<float>(ms);
    health_pub_->publish(h);

    std_msgs::msg::Bool d;
    d.data = active != mon::NOMINAL;
    degraded_pub_->publish(d);

    if (active != last_active_) {
      RCLCPP_WARN(get_logger(), "mode %s -> %s (frame: camera_lost %d radar_lost %d reasons 0x%x)",
                  mon::modeName(last_active_), mon::modeName(active), a.camera_lost, a.radar_lost, a.reasons);
      last_active_ = active;
    }
    if (source == rcf_msgs::msg::SensorHealth::SOURCE_FRAME) ++per_mode_[active];

    diagnostic_msgs::msg::DiagnosticArray da;
    da.header.stamp = stamp;
    diagnostic_msgs::msg::DiagnosticStatus s;
    s.name = "rcf_safety_monitor: perception mode";
    s.hardware_id = "front camera + front radar";
    s.level = active == mon::NOMINAL ? diagnostic_msgs::msg::DiagnosticStatus::OK
              : active == mon::UNAVAILABLE ? diagnostic_msgs::msg::DiagnosticStatus::ERROR
                                           : diagnostic_msgs::msg::DiagnosticStatus::WARN;
    s.message = mon::modeName(active);
    auto kv = [&s](const std::string& k, const std::string& v) {
      diagnostic_msgs::msg::KeyValue x;
      x.key = k;
      x.value = v;
      s.values.push_back(x);
    };
    kv("frame_mode", mon::modeName(a.mode));
    kv("reasons", std::to_string(a.reasons));
    kv("cam_std", std::to_string(a.camera.std));
    kv("cam_sharpness", std::to_string(a.camera.sharpness));
    kv("radar_points", std::to_string(a.radar_points));
    kv("cam_stuck_share", std::to_string(stuck_share));
    da.status.push_back(s);
    diag_pub_->publish(da);
  }

  mon::Thresholds thr_;
  mon::ModeStateMachine sm_;
  double radar_wait_s_ = 0.2, camera_timeout_s_ = 0.25, radar_timeout_s_ = 0.25;
  int decode_scale_ = 2;
  mon::FrameChange fc_;
  mon::TemporalBlockage tb_;
  double speed_ = 0.0;
  mon::OddCheck odd_;
  bool ego_lost_ = false;
  bool ego_inconsistent_ = false;
  rclcpp::Subscription<rcf_msgs::msg::RadarHealth>::SharedPtr rh_sub_;
  Clock::time_point last_twist_{};
  std::size_t ego_watchdog_steps_ = 0;
  mon::Assessment last_{};
  bool radar_stream_lost_ = false;
  Clock::time_point last_scan_{};
  rcf_fusion_trt::JpegDecoder jpeg_;
  std::map<std::int64_t, TimedImage> images_;
  std::map<std::int64_t, int> radar_;
  Clock::time_point last_image_{}, last_watchdog_{};
  mon::Mode last_active_ = mon::NOMINAL;
  std::vector<double> proc_ms_;
  std::size_t no_radar_ = 0, watchdog_steps_ = 0, radar_watchdog_steps_ = 0, frozen_ = 0, blocked_ = 0;
  std::array<std::size_t, 5> per_mode_{};
  rclcpp::Publisher<rcf_msgs::msg::SensorHealth>::SharedPtr health_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr degraded_pub_;
  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr diag_pub_;
  rclcpp::Subscription<CompressedImage>::SharedPtr img_sub_;
  rclcpp::Subscription<PointCloud2>::SharedPtr radar_sub_, scan_sub_;
  rclcpp::Subscription<geometry_msgs::msg::TwistWithCovarianceStamped>::SharedPtr twist_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char** argv) {
  // no exception may leave main (bugprone-exception-escape): report it and exit with an error code
  try {
    rclcpp::init(argc, argv);
    {
      auto node = std::make_shared<MonitorNode>();
      rclcpp::spin(node);
    }
    rclcpp::shutdown();
    return 0;
  } catch (const std::exception& e) {
    RCLCPP_FATAL(rclcpp::get_logger("safety_monitor"), "%s", e.what());
  } catch (...) {
    RCLCPP_FATAL(rclcpp::get_logger("safety_monitor"), "unknown exception");
  }
  return 1;
}
