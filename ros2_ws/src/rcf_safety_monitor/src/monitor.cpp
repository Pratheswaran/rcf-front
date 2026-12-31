#include "rcf_safety_monitor/monitor.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace rcf::monitor {

namespace {
// population mean and standard deviation, two-pass (as numpy)
void meanStd(const std::vector<double>& v, double& mean, double& sd) {
  double s = 0.0;
  for (double x : v) s += x;
  mean = s / static_cast<double>(v.size());
  double q = 0.0;
  for (double x : v) q += (x - mean) * (x - mean);
  sd = std::sqrt(q / static_cast<double>(v.size()));
}
}  // namespace

std::vector<std::uint32_t> blockSums(const std::uint8_t* rgb, int width, int height) {
  const int H = (height / 4) * 4, W = (width / 4) * 4;
  const int w = W / 4;
  std::vector<std::uint32_t> sum(static_cast<size_t>(H / 4) * static_cast<size_t>(w), 0);
  for (int y = 0; y < H; ++y) {
    const std::uint8_t* row = rgb + static_cast<size_t>(y) * static_cast<size_t>(width) * 3;
    for (int x = 0; x < W; ++x)
      sum[static_cast<size_t>(y / 4) * static_cast<size_t>(w) + static_cast<size_t>(x / 4)] +=
          static_cast<std::uint32_t>(row[3 * static_cast<size_t>(x)]) + row[3 * static_cast<size_t>(x) + 1] +
          row[3 * static_cast<size_t>(x) + 2];
  }
  return sum;
}

double FrameChange::update(const std::uint8_t* rgb, int width, int height) {
  std::vector<std::uint32_t> s = blockSums(rgb, width, height);
  double change = std::numeric_limits<double>::infinity();
  if (!prev_.empty() && prev_.size() == s.size()) {
    std::int64_t total = 0;   // exact: |difference| of integer sums, divided once (as the Python reference)
    for (size_t i = 0; i < s.size(); ++i)
      total += s[i] > prev_[i] ? static_cast<std::int64_t>(s[i] - prev_[i]) : static_cast<std::int64_t>(prev_[i] - s[i]);
    change = static_cast<double>(total) / (48.0 * static_cast<double>(s.size()));
  }
  prev_ = std::move(s);
  return change;
}

CameraHealth cameraHealth(const std::uint8_t* rgb, int width, int height, const Thresholds& t) {
  // grey = 4x4 block mean of the channel mean on the largest multiple-of-4 crop, from exact integer block sums
  // divided once (bit-identical to the Python reference, so blocks exactly at the 20 / 250 limits cannot flip)
  const int w = ((width / 4) * 4) / 4, h = ((height / 4) * 4) / 4;
  const std::vector<std::uint32_t> sum = blockSums(rgb, width, height);
  std::vector<double> grey(sum.size());
  for (size_t i = 0; i < sum.size(); ++i) grey[i] = static_cast<double>(sum[i]) / 48.0;

  CameraHealth c{};
  meanStd(grey, c.mean, c.std);
  size_t dark = 0, sat = 0;
  for (double g : grey) {
    dark += g < 20.0;
    sat += g > 250.0;
  }
  c.dark_frac = static_cast<double>(dark) / static_cast<double>(grey.size());
  c.saturated_frac = static_cast<double>(sat) / static_cast<double>(grey.size());

  const int ty = 8, tx = 14, th = h / ty, tw = w / tx;
  int featureless = 0;
  std::vector<double> tile(static_cast<size_t>(th) * static_cast<size_t>(tw));
  for (int a = 0; a < ty; ++a) {
    for (int b = 0; b < tx; ++b) {
      size_t k = 0;
      for (int y = a * th; y < (a + 1) * th; ++y)
        for (int x = b * tw; x < (b + 1) * tw; ++x) tile[k++] = grey[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)];
      double m, sd;
      meanStd(tile, m, sd);
      featureless += sd < t.cam_tile_std;
    }
  }
  c.featureless_frac = static_cast<double>(featureless) / (ty * tx);

  std::vector<double> lap;
  lap.reserve(static_cast<size_t>(h - 2) * static_cast<size_t>(w - 2));
  auto G = [&](int y, int x) { return grey[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)]; };
  for (int y = 1; y < h - 1; ++y)
    for (int x = 1; x < w - 1; ++x) lap.push_back(G(y, x) * 4 - G(y - 1, x) - G(y + 1, x) - G(y, x - 1) - G(y, x + 1));
  double lm, lsd;
  meanStd(lap, lm, lsd);
  c.sharpness = lsd * lsd;
  return c;
}

double stuckShare(const std::vector<std::uint32_t>& now, const std::vector<std::uint32_t>& old, int bw, int bh,
                  const Thresholds& t) {
  constexpr int kTy = 8, kTx = 14;
  const int th = bh / kTy, tw = bw / kTx;
  const double n = 48.0 * th * tw;   // block sums are R+G+B over 16 pixels
  int stuck = 0;
  for (int ty = 0; ty < kTy; ++ty) {
    for (int tx = 0; tx < kTx; ++tx) {
      std::int64_t d = 0, m = 0;
      for (int y = ty * th; y < (ty + 1) * th; ++y) {
        for (int x = tx * tw; x < (tx + 1) * tw; ++x) {
          const std::size_t i = static_cast<std::size_t>(y) * static_cast<std::size_t>(bw) + static_cast<std::size_t>(x);
          d += now[i] > old[i] ? static_cast<std::int64_t>(now[i] - old[i]) : static_cast<std::int64_t>(old[i] - now[i]);
          m += now[i];
        }
      }
      const double dd = static_cast<double>(d), mm = static_cast<double>(m);
      stuck += (dd < t.cam_stuck_change * n && mm >= t.cam_info_dark * n && mm <= t.cam_info_bright * n) ? 1 : 0;
    }
  }
  return static_cast<double>(stuck) / static_cast<double>(kTy * kTx);
}

void TemporalBlockage::reset() {
  hist_.clear();
  has_since_ = has_last_ = blocked_ = false;
  since_ = last_t_ = 0.0;
  share_ = std::numeric_limits<double>::quiet_NaN();
}

bool TemporalBlockage::update(double t, const std::uint8_t* rgb, int width, int height, double speed) {
  std::vector<std::uint32_t> s = blockSums(rgb, width, height);
  if (!hist_.empty() && hist_.back().second.size() != s.size()) hist_.clear();
  hist_.emplace_back(t, std::move(s));
  while (hist_.size() >= 2 && t - hist_[1].first >= t_.cam_stuck_lag_s) hist_.pop_front();
  const double dt = has_last_ ? t - last_t_ : 0.0;
  last_t_ = t;
  has_last_ = true;
  const double old_t = hist_.front().first;
  if (speed <= t_.cam_stuck_min_speed || t - old_t < t_.cam_stuck_lag_s) {
    share_ = std::numeric_limits<double>::quiet_NaN();
    return blocked_;   // cannot judge: hold the state
  }
  share_ = stuckShare(hist_.back().second, hist_.front().second, (width / 4), (height / 4), t_);
  const bool over = share_ >= t_.cam_stuck_share;
  if (over != blocked_) {
    since_ = (has_since_ ? since_ : 0.0) + dt;
    has_since_ = true;
    if (since_ >= t_.cam_stuck_persist_s) {
      blocked_ = over;
      has_since_ = false;
    }
  } else {
    has_since_ = false;
  }
  return blocked_;
}

Assessment assess(const std::uint8_t* rgb, int width, int height, int radar_points, const Thresholds& t,
                  bool frozen, bool radar_stream_lost, bool blocked, bool ego_inconsistent) {
  Assessment a{};
  a.radar_points = radar_points;
  a.camera_lost = true;
  if (rgb != nullptr) {
    a.camera = cameraHealth(rgb, width, height, t);
    a.camera_lost = a.camera.std < t.cam_lost_std || frozen;
  }
  if (!a.camera_lost) {
    if (a.camera.featureless_frac > t.cam_featureless_frac) a.reasons |= CAM_FEATURELESS;
    if (a.camera.dark_frac > t.cam_dark_frac) a.reasons |= CAM_DARK;
    if (a.camera.saturated_frac > t.cam_saturated_frac) a.reasons |= CAM_SATURATED;
    if (a.camera.sharpness < t.cam_sharpness) a.reasons |= CAM_BLUR;
    if (blocked) a.reasons |= CAM_BLOCKED;
  }
  if (ego_inconsistent) a.reasons |= EGO_INCONSISTENT;   // ego motion not trustworthy: no autonomous braking
  a.radar_lost = radar_points <= t.radar_lost_points || radar_stream_lost;
  if (a.camera_lost && a.radar_lost) a.mode = UNAVAILABLE;
  else if (a.camera_lost) a.mode = FALLBACK_RADAR;
  else if (a.radar_lost) a.mode = FALLBACK_CAMERA;
  else a.mode = a.reasons ? DEGRADED : NOMINAL;
  return a;
}

Mode ModeStateMachine::step(bool camera_lost, bool radar_lost, Mode frame_mode, bool camera_stream_lost,
                            bool radar_stream_lost, bool unavailable) {
  camera_lost = camera_lost || camera_stream_lost;
  radar_lost = radar_lost || radar_stream_lost;
  // a stream watchdog enters the fallback at once: its timeout already is the persistence check
  lost_cam_ = camera_stream_lost ? std::max(lost_cam_ + 1, enter_) : camera_lost ? lost_cam_ + 1 : 0;
  lost_rad_ = radar_stream_lost ? std::max(lost_rad_ + 1, enter_) : radar_lost ? lost_rad_ + 1 : 0;
  const bool cam_out = lost_cam_ >= enter_, rad_out = lost_rad_ >= enter_;
  Mode target;
  if (unavailable || (cam_out && rad_out)) target = UNAVAILABLE;
  else if (cam_out) target = FALLBACK_RADAR;
  else if (rad_out) target = FALLBACK_CAMERA;
  else target = (frame_mode == NOMINAL || frame_mode == DEGRADED) ? frame_mode : mode_;
  const bool in_fallback = mode_ == FALLBACK_RADAR || mode_ == FALLBACK_CAMERA || mode_ == UNAVAILABLE;
  if (in_fallback && (target == NOMINAL || target == DEGRADED)) {
    healthy_ = (camera_lost || radar_lost) ? 0 : healthy_ + 1;
    if (healthy_ < exit_) target = mode_;   // hold the fallback until healthy long enough
  } else {
    healthy_ = 0;
  }
  mode_ = target;
  return target;
}

const char* modeName(Mode m) {
  static const char* names[] = {"NOMINAL", "DEGRADED", "FALLBACK_RADAR", "FALLBACK_CAMERA", "UNAVAILABLE"};
  return names[m];
}

}  // namespace rcf::monitor
