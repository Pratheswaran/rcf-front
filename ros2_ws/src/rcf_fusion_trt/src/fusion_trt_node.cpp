// ROS 2 node: front camera image + model radar input -> 3D detections with the TensorRT fusion engine.
//
// Subscribes  /camera/front/image/compressed  sensor_msgs/CompressedImage (original JPEG)
//             /camera/front/camera_info       sensor_msgs/CameraInfo (intrinsics of the original image)
//             /radar/front/features           sensor_msgs/PointCloud2 from radar_preproc (reference = camera):
//                                             x y z rcs vx vy age dyn_prop in base_link at the image time,
//                                             stamped with the image time
//             /tf, /tf_static                 base_link -> cam_front (camera mounting)
// Publishes   /perception/objects             rcf_msgs/DetectedObjectArray (score >= score_threshold), with
//                                             position / velocity covariance from the conformal 90 % radius of
//                                             the class and range bin (config/uncertainty.yaml)
//             /perception/detections          visualization_msgs/MarkerArray, the same objects as CUBEs (Foxglove)
//
// Image and radar are paired by EXACT stamp (radar_preproc stamps its cloud with the image time).
// Pipeline per pair (every step verified against Python, Week 9): libjpeg-turbo decode -> antialiased
// resize to 800x448 (bit-exact Pillow) -> engine (fp16conv, ADR-0012) -> CenterPoint decode.
#include <algorithm>
#include <array>
#include <cstdio>
#include <chrono>
#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <tf2_msgs/msg/tf_message.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include "rcf_msgs/msg/detected_object_array.hpp"

#include "rcf_fusion_trt/decode.hpp"
#include "rcf_fusion_trt/image_preproc.hpp"
#include "rcf_fusion_trt/jpeg_decode.hpp"
#include "rcf_fusion_trt/trt_engine.hpp"

using sensor_msgs::msg::CameraInfo;
using sensor_msgs::msg::CompressedImage;
using sensor_msgs::msg::PointCloud2;
using visualization_msgs::msg::Marker;
using visualization_msgs::msg::MarkerArray;

namespace {

constexpr int kW = 800, kH = 448, kMaxPoints = 1024, kFeat = 8;
const char* kClasses[] = {"car", "truck_bus", "pedestrian", "cyclist"};
const double kSigmaPerR90 = 1.0 / 2.1459660262893472;   // isotropic 2D Gaussian: r90 = sigma * sqrt(2 ln 10)

std::int64_t toUs(const builtin_interfaces::msg::Time& t) {
  return static_cast<std::int64_t>(t.sec) * 1000000 + static_cast<std::int64_t>(t.nanosec / 1000);
}

double ms(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

struct Stat {
  double sum = 0, max = 0;
  std::size_t n = 0;
  std::vector<double> all;
  void add(double v) {
    sum += v;
    max = std::max(max, v);
    ++n;
    all.push_back(v);
  }
  double p(double q) const {
    if (all.empty()) return 0.0;
    std::vector<double> s = all;
    std::sort(s.begin(), s.end());
    return s[std::min(s.size() - 1, static_cast<std::size_t>(q / 100.0 * static_cast<double>(s.size())))];
  }
};

}  // namespace

class FusionTrtNode : public rclcpp::Node {
 public:
  FusionTrtNode() : Node("fusion_trt") {
    const std::string engine = declare_parameter("engine", std::string("checkpoints/engines/rcf_fusion_v0.2_fp16conv.plan"));
    score_threshold_ = declare_parameter("score_threshold", 0.3);
    camera_frame_ = declare_parameter("camera_frame", std::string("cam_front"));
    engine_ = std::make_unique<rcf_fusion_trt::TrtEngine>(engine);
    image_buf_.resize(static_cast<std::size_t>(3) * kH * kW);
    points_.assign(static_cast<std::size_t>(kMaxPoints) * kFeat, 0.0f);
    mask_.assign(kMaxPoints, 0.0f);
    hm_.resize(engine_->tensor("heatmap").numel);
    reg_.resize(engine_->tensor("regression").numel);

    range_bins_ = declare_parameter("range_bins", std::vector<double>{});
    for (int c = 0; c < 4; ++c) {
      pos_r90_[static_cast<std::size_t>(c)] = declare_parameter("position_r90_" + std::string(kClasses[c]), std::vector<double>{});
      vel_r90_[static_cast<std::size_t>(c)] = declare_parameter("velocity_r90_" + std::string(kClasses[c]), std::vector<double>{});
      have_uncertainty_ = !range_bins_.empty() && pos_r90_[static_cast<std::size_t>(c)].size() + 1 == range_bins_.size() &&
                          vel_r90_[static_cast<std::size_t>(c)].size() + 1 == range_bins_.size() && (c == 0 || have_uncertainty_);
    }
    if (!have_uncertainty_) {
      RCLCPP_WARN(get_logger(), "no uncertainty parameters (--params-file config/uncertainty.yaml): covariances set to -1");
    }
    obj_pub_ = create_publisher<rcf_msgs::msg::DetectedObjectArray>("/perception/objects", rclcpp::QoS(10));
    pub_ = create_publisher<MarkerArray>("/perception/detections", rclcpp::QoS(10));
    const auto sensor = rclcpp::SensorDataQoS().keep_last(10);
    img_sub_ = create_subscription<CompressedImage>("/camera/front/image/compressed", sensor,
        [this](CompressedImage::ConstSharedPtr m) {
          images_[toUs(m->header.stamp)] = {m, std::chrono::steady_clock::now()};
          tryProcess();
        });
    info_sub_ = create_subscription<CameraInfo>("/camera/front/camera_info", sensor,
        [this](CameraInfo::ConstSharedPtr m) { info_ = m; });
    radar_sub_ = create_subscription<PointCloud2>("/radar/front/features", rclcpp::QoS(10),
        [this](PointCloud2::ConstSharedPtr m) {
          radar_[toUs(m->header.stamp)] = {m, std::chrono::steady_clock::now()};
          tryProcess();
        });
    auto on_tf = [this](tf2_msgs::msg::TFMessage::ConstSharedPtr m) { onTf(*m); };
    tf_sub_ = create_subscription<tf2_msgs::msg::TFMessage>("/tf", rclcpp::QoS(100), on_tf);
    tf_static_sub_ = create_subscription<tf2_msgs::msg::TFMessage>("/tf_static", rclcpp::QoS(10).transient_local(), on_tf);
    stats_timer_ = create_wall_timer(std::chrono::seconds(5), [this] { logStats(); });
    RCLCPP_INFO(get_logger(), "fusion_trt: engine %s, activations %.0f MB, publishing score >= %.2f",
                engine.c_str(), static_cast<double>(engine_->deviceMemoryBytes()) / 1e6, score_threshold_);
  }

  ~FusionTrtNode() override {
    logged_ = 0;
    logStats();
  }

 private:
  template <typename M>
  struct Timed {
    typename M::ConstSharedPtr msg;
    std::chrono::steady_clock::time_point arrival;
  };

  void onTf(const tf2_msgs::msg::TFMessage& msg) {
    for (const auto& tr : msg.transforms) {
      if (tr.header.frame_id != "base_link" || tr.child_frame_id != camera_frame_) continue;
      const auto& q = tr.transform.rotation;
      const auto& t = tr.transform.translation;
      const double w = q.w, x = q.x, y = q.y, z = q.z;
      const double n = std::sqrt(w * w + x * x + y * y + z * z);
      const double a = w / n, b = x / n, c = y / n, d = z / n;
      const double R[9] = {1 - 2 * (c * c + d * d), 2 * (b * c - a * d), 2 * (b * d + a * c),
                           2 * (b * c + a * d), 1 - 2 * (b * b + d * d), 2 * (c * d - a * b),
                           2 * (b * d - a * c), 2 * (c * d + a * b), 1 - 2 * (b * b + c * c)};
      const double T[3] = {t.x, t.y, t.z};
      for (int r = 0; r < 3; ++r) {
        for (int k = 0; k < 3; ++k) ego_from_cam_[static_cast<std::size_t>(r * 4 + k)] = static_cast<float>(R[r * 3 + k]);
        ego_from_cam_[static_cast<std::size_t>(r * 4 + 3)] = static_cast<float>(T[r]);
      }
      ego_from_cam_[12] = ego_from_cam_[13] = ego_from_cam_[14] = 0.0f;
      ego_from_cam_[15] = 1.0f;
      have_mount_ = true;
    }
  }

  void tryProcess() {
    // pair by exact stamp; drop unpaired entries more than 1 s older than the newest image
    while (!images_.empty()) {
      const auto it = images_.begin();
      const auto r = radar_.find(it->first);
      if (r != radar_.end() && info_ && have_mount_) {
        process(it->first, it->second, r->second);
        images_.erase(it);
        radar_.erase(r);
        continue;
      }
      if (!images_.empty() && images_.rbegin()->first - it->first > 1000000) {
        ++dropped_;
        images_.erase(it);
        continue;
      }
      break;
    }
    while (!radar_.empty() && !images_.empty() && radar_.begin()->first < images_.begin()->first - 1000000) {
      radar_.erase(radar_.begin());
    }
  }

  void process(std::int64_t stamp, const Timed<CompressedImage>& img, const Timed<PointCloud2>& radar) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto paired = std::max(img.arrival, radar.arrival);
    // camera: decode, resize, layout, intrinsics
    const auto full = jpeg_.decode(img.msg->data.data(), img.msg->data.size());
    const auto t1 = std::chrono::steady_clock::now();
    const auto small = rcf_fusion_trt::resizeBilinearAA(full, kW, kH);
    rcf_fusion_trt::toCHWFloat(small, image_buf_.data());
    double K[9];
    for (int i = 0; i < 9; ++i) K[i] = info_->k[static_cast<std::size_t>(i)];
    float Ks[9];
    rcf_fusion_trt::scaleIntrinsics(K, full.width, full.height, kW, kH, Ks);
    const auto t2 = std::chrono::steady_clock::now();
    // radar: first kMaxPoints points (newest scans first) + mask
    const std::size_t n = static_cast<std::size_t>(radar.msg->width) * radar.msg->height;
    const std::size_t k = std::min<std::size_t>(n, kMaxPoints);
    if (n > kMaxPoints) ++truncated_;
    std::fill(points_.begin(), points_.end(), 0.0f);
    std::fill(mask_.begin(), mask_.end(), 0.0f);
    if (n > 0) {
      sensor_msgs::PointCloud2ConstIterator<float> it(*radar.msg, "x");   // 8 consecutive float32 fields
      for (std::size_t i = 0; i < k; ++i, ++it) {
        for (int j = 0; j < kFeat; ++j) points_[i * kFeat + static_cast<std::size_t>(j)] = (&it[0])[j];
        mask_[i] = 1.0f;
      }
    }
    // engine
    engine_->setInput("image", image_buf_.data(), image_buf_.size());
    engine_->setInput("K", Ks, 9);
    engine_->setInput("ego_from_cam", ego_from_cam_.data(), 16);
    engine_->setInput("points", points_.data(), points_.size());
    engine_->setInput("point_mask", mask_.data(), mask_.size());
    engine_->enqueue();
    engine_->getOutput("heatmap", hm_.data(), hm_.size());
    engine_->getOutput("regression", reg_.data(), reg_.size());
    const auto t3 = std::chrono::steady_clock::now();
    const auto dets = rcf_fusion_trt::decode(hm_.data(), reg_.data(), rcf_fusion_trt::DecodeParams{});
    publish(img.msg->header.stamp, dets);
    const auto t4 = std::chrono::steady_clock::now();
    s_wait_.add(ms(paired, t0));
    s_decode_.add(ms(t0, t1));
    s_resize_.add(ms(t1, t2));
    s_engine_.add(ms(t2, t3));
    s_post_.add(ms(t3, t4));
    s_total_.add(ms(t0, t4));
    (void)stamp;
  }

  // conformal 90 % radius of a class at a range -> per-axis variance (the last bin also covers longer ranges)
  double variance(const std::array<std::vector<double>, 4>& table, int label, double range) const {
    if (!have_uncertainty_) return -1.0;
    std::size_t b = 0;
    while (b + 2 < range_bins_.size() && range >= range_bins_[b + 1]) ++b;
    const double sigma = table[static_cast<std::size_t>(label)][b] * kSigmaPerR90;
    return sigma * sigma;
  }

  void publish(const builtin_interfaces::msg::Time& stamp, const std::vector<rcf_fusion_trt::Detection>& dets) {
    rcf_msgs::msg::DetectedObjectArray objs;
    objs.header.stamp = stamp;
    objs.header.frame_id = "base_link";
    for (const auto& d : dets) {
      if (d.score < score_threshold_) continue;
      rcf_msgs::msg::DetectedObject o;
      o.classification = static_cast<uint8_t>(d.label);
      o.score = d.score;
      o.position.x = d.x;
      o.position.y = d.y;
      o.position.z = d.z;
      o.yaw = d.yaw;
      o.size.x = d.l;
      o.size.y = d.w;
      o.size.z = d.h;
      o.velocity.x = d.vx;
      o.velocity.y = d.vy;
      const double range = std::hypot(static_cast<double>(d.x), static_cast<double>(d.y));
      const auto pv = static_cast<float>(variance(pos_r90_, d.label, range));
      const auto vv = static_cast<float>(variance(vel_r90_, d.label, range));
      o.position_covariance = {pv, 0.0f, 0.0f, pv};
      o.velocity_covariance = {vv, 0.0f, 0.0f, vv};
      objs.objects.push_back(o);
    }
    obj_pub_->publish(objs);
    MarkerArray arr;
    Marker clear;
    clear.header.stamp = stamp;
    clear.header.frame_id = "base_link";
    clear.action = Marker::DELETEALL;
    arr.markers.push_back(clear);
    int id = 0;
    for (const auto& d : dets) {
      if (d.score < score_threshold_) continue;
      Marker m;
      m.header.stamp = stamp;
      m.header.frame_id = "base_link";
      m.ns = kClasses[d.label];
      m.id = id++;
      m.type = Marker::CUBE;
      m.action = Marker::ADD;
      m.pose.position.x = d.x;
      m.pose.position.y = d.y;
      m.pose.position.z = d.z;
      m.pose.orientation.z = std::sin(d.yaw / 2.0);
      m.pose.orientation.w = std::cos(d.yaw / 2.0);
      m.scale.x = d.l;
      m.scale.y = d.w;
      m.scale.z = d.h;
      m.color.a = 0.6f;
      m.color.r = d.label == 2 || d.label == 3 ? 1.0f : 0.1f;
      m.color.g = d.label == 0 ? 0.8f : 0.3f;
      m.color.b = d.label == 1 ? 1.0f : 0.2f;
      m.text = std::to_string(d.score) + " " + std::to_string(d.vx) + " " + std::to_string(d.vy);
      arr.markers.push_back(m);
    }
    ++frames_;
    objects_ += static_cast<std::size_t>(id);
    pub_->publish(arr);
  }

  void logStats() {
    if (frames_ == 0 || frames_ == logged_) return;
    logged_ = frames_;
    RCLCPP_INFO(get_logger(),
                "frames %zu (%.1f objects/frame), unpaired images dropped %zu, radar truncated %zu | ms median/p99: "
                "wait %.2f/%.2f, jpeg %.2f/%.2f, resize %.2f/%.2f, engine %.2f/%.2f, decode+publish %.2f/%.2f, "
                "total %.2f/%.2f",
                frames_, static_cast<double>(objects_) / static_cast<double>(frames_), dropped_, truncated_,
                s_wait_.p(50), s_wait_.p(99), s_decode_.p(50), s_decode_.p(99), s_resize_.p(50), s_resize_.p(99),
                s_engine_.p(50), s_engine_.p(99), s_post_.p(50), s_post_.p(99), s_total_.p(50), s_total_.p(99));
  }

  double score_threshold_ = 0.3;
  std::string camera_frame_;
  std::unique_ptr<rcf_fusion_trt::TrtEngine> engine_;
  rcf_fusion_trt::JpegDecoder jpeg_;
  std::vector<float> image_buf_, points_, mask_, hm_, reg_;
  std::array<float, 16> ego_from_cam_{};
  bool have_mount_ = false;
  CameraInfo::ConstSharedPtr info_;
  std::map<std::int64_t, Timed<CompressedImage>> images_;
  std::map<std::int64_t, Timed<PointCloud2>> radar_;
  rclcpp::Publisher<MarkerArray>::SharedPtr pub_;
  rclcpp::Publisher<rcf_msgs::msg::DetectedObjectArray>::SharedPtr obj_pub_;
  std::vector<double> range_bins_;
  std::array<std::vector<double>, 4> pos_r90_, vel_r90_;
  bool have_uncertainty_ = false;
  rclcpp::Subscription<CompressedImage>::SharedPtr img_sub_;
  rclcpp::Subscription<CameraInfo>::SharedPtr info_sub_;
  rclcpp::Subscription<PointCloud2>::SharedPtr radar_sub_;
  rclcpp::Subscription<tf2_msgs::msg::TFMessage>::SharedPtr tf_sub_, tf_static_sub_;
  rclcpp::TimerBase::SharedPtr stats_timer_;
  std::size_t frames_ = 0, objects_ = 0, dropped_ = 0, truncated_ = 0, logged_ = 0;
  Stat s_wait_, s_decode_, s_resize_, s_engine_, s_post_, s_total_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<FusionTrtNode>());
  } catch (const std::exception& e) {
    fprintf(stderr, "fusion_trt: %s\n", e.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
