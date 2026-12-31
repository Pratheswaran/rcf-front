// Sensor health monitor and perception mode selection: C++ port of perception/rcf/monitor (ADR-0011),
// checked against the Python reference with golden files (synthetic patterns in CI, real images locally).
//
// Per frame, cheap explicit checks on the raw inputs (no neural network), on the image the fusion node feeds
// the network (800x448 RGB after one antialiased resize):
//   camera  global contrast (std of 4x4 block-averaged grey levels), dark / saturated block fractions,
//           share of textureless tiles (8 x 14 tiles), sharpness (variance of a Laplacian on the block grid)
//   radar   number of points in the accumulated scan
// Modes: NOMINAL, DEGRADED (partial degradation: fused model, degraded flag), FALLBACK_RADAR (camera lost),
// FALLBACK_CAMERA (radar lost), UNAVAILABLE (both lost). ModeStateMachine debounces: a fallback after
// enter_frames lost frames, recovery after exit_frames healthy frames.
// Across frames and streams (after the Step 65 fault campaign): FrameChange flags a frozen image (mean block-grey
// change below cam_frozen_change counts as a lost camera frame); a stream watchdog in the node passes
// camera_stream_lost / radar_stream_lost, which enter the fallback at once (the timeout is the persistence check).
// TemporalBlockage (ADR-0023): share of tiles that stopped changing over cam_stuck_lag_s while moving -> reason
// CAM_BLOCKED (DEGRADED); see rcf.monitor for the rule and the evidence behind the thresholds.
#pragma once

#include <cstdint>
#include <deque>
#include <limits>
#include <utility>
#include <vector>

namespace rcf::monitor {

enum Mode : std::uint8_t { NOMINAL = 0, DEGRADED = 1, FALLBACK_RADAR = 2, FALLBACK_CAMERA = 3, UNAVAILABLE = 4 };
enum Reason : std::uint8_t {
  CAM_FEATURELESS = 1, CAM_DARK = 2, CAM_SATURATED = 4, CAM_BLUR = 8, CAM_BLOCKED = 16,
  EGO_INCONSISTENT = 32   // radar_health_node: CAN and radar ego speed disagree (REQ_SYS_008, v1.1)
};

struct Thresholds {            // defaults = provisional values; the node loads the calibrated ones
  double cam_lost_std = 4.0;
  double cam_featureless_frac = 0.25;
  double cam_tile_std = 4.0;
  double cam_dark_frac = 0.30;
  double cam_saturated_frac = 0.10;
  double cam_sharpness = 150.0;
  int radar_lost_points = 0;
  double cam_frozen_change = 0.2;   // mean |change| of block grey vs previous frame below this: frozen
  double cam_stuck_change = 0.5;    // tile mean |grey change| over cam_stuck_lag_s below this: stuck
  double cam_stuck_share = 0.11;    // share of stuck tiles at or above this ...
  double cam_stuck_persist_s = 0.5; // ... for this long while moving: camera blocked
  double cam_stuck_lag_s = 1.0;     // s between the compared frames
  double cam_stuck_min_speed = 2.0; // m/s; at or below, the blockage check holds its state
  double cam_info_dark = 10.0;      // tiles with mean grey outside [dark, bright] cannot show change
  double cam_info_bright = 245.0;
  double odd_max_speed = 70.0 / 3.6;        // m/s; above: function unavailable (REQ_SYS_016)
  double odd_speed_hysteresis = 2.0 / 3.6;  // m/s below the limit before it is released
  double ego_timeout_s = 0.2;               // s without ego twist: function unavailable (node watchdog)
};

struct CameraHealth {
  double std, mean, dark_frac, saturated_frac, featureless_frac, sharpness;
};

struct Assessment {
  Mode mode;
  bool camera_lost, radar_lost;
  std::uint8_t reasons;        // bitmask of Reason
  CameraHealth camera;
  int radar_points;
};

// rgb: interleaved 8-bit RGB, row-major, width x height (same layout as rcf_fusion_trt::ImageU8).
// Exact integer sums of R+G+B over 4x4 blocks on the largest multiple-of-4 crop (row-major, (H/4) x (W/4)).
std::vector<std::uint32_t> blockSums(const std::uint8_t* rgb, int width, int height);
CameraHealth cameraHealth(const std::uint8_t* rgb, int width, int height, const Thresholds& t);
// frozen: the image did not change against the previous frame (camera lost);
// radar_stream_lost: the radar stream watchdog has fired (radar lost whatever the point count).
Assessment assess(const std::uint8_t* rgb, int width, int height, int radar_points, const Thresholds& t,
                  bool frozen = false, bool radar_stream_lost = false, bool blocked = false,
                  bool ego_inconsistent = false);

// Share of the 8 x 14 tiles that did not change between two block-sum grids of bw x bh blocks (exact integers).
double stuckShare(const std::vector<std::uint32_t>& now, const std::vector<std::uint32_t>& old, int bw, int bh,
                  const Thresholds& t);

// Covered-lens check across frames (bit-identical to rcf.monitor.TemporalBlockage). share() is NaN when the
// frame could not be judged (standstill, or less than cam_stuck_lag_s of history).
class TemporalBlockage {
 public:
  explicit TemporalBlockage(const Thresholds& t = Thresholds{}) : t_(t) {}
  bool update(double t, const std::uint8_t* rgb, int width, int height, double speed);
  bool blocked() const { return blocked_; }
  double share() const { return share_; }
  void reset();

 private:
  Thresholds t_;
  std::deque<std::pair<double, std::vector<std::uint32_t>>> hist_;
  double since_ = 0.0, last_t_ = 0.0;
  bool has_since_ = false, has_last_ = false, blocked_ = false;
  double share_ = std::numeric_limits<double>::quiet_NaN();
};

// Mean absolute change of the block-grey grid against the previous frame [grey levels], from exact integer
// sums (bit-identical to rcf.monitor.FrameChange). Infinity for the first frame and after reset().
class FrameChange {
 public:
  double update(const std::uint8_t* rgb, int width, int height);
  void reset() { prev_.clear(); }

 private:
  std::vector<std::uint32_t> prev_;
};

// Ego speed above the ODD limit with hysteresis (REQ_SYS_016; same as rcf.monitor.OddCheck).
class OddCheck {
 public:
  explicit OddCheck(const Thresholds& t = Thresholds{}) : t_(t) {}
  bool update(double speed) {
    over_ = speed > (over_ ? t_.odd_max_speed - t_.odd_speed_hysteresis : t_.odd_max_speed);
    return over_;
  }
  bool over() const { return over_; }

 private:
  Thresholds t_;
  bool over_ = false;
};

class ModeStateMachine {
 public:
  explicit ModeStateMachine(int enter_frames = 2, int exit_frames = 5) : enter_(enter_frames), exit_(exit_frames) {}
  // unavailable: outside the ODD or ego motion lost (REQ_SYS_016) -> UNAVAILABLE at once
  Mode step(bool camera_lost, bool radar_lost, Mode frame_mode, bool camera_stream_lost = false,
           bool radar_stream_lost = false, bool unavailable = false);
  Mode mode() const { return mode_; }

 private:
  int enter_, exit_;
  Mode mode_ = NOMINAL;
  int lost_cam_ = 0, lost_rad_ = 0, healthy_ = 0;
};

const char* modeName(Mode m);

}  // namespace rcf::monitor
