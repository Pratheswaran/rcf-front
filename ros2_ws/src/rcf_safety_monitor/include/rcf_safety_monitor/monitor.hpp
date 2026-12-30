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
#pragma once

#include <cstdint>
#include <limits>
#include <vector>

namespace rcf::monitor {

enum Mode : std::uint8_t { NOMINAL = 0, DEGRADED = 1, FALLBACK_RADAR = 2, FALLBACK_CAMERA = 3, UNAVAILABLE = 4 };
enum Reason : std::uint8_t { CAM_FEATURELESS = 1, CAM_DARK = 2, CAM_SATURATED = 4, CAM_BLUR = 8 };

struct Thresholds {            // defaults = provisional values; the node loads the calibrated ones
  double cam_lost_std = 4.0;
  double cam_featureless_frac = 0.25;
  double cam_tile_std = 4.0;
  double cam_dark_frac = 0.30;
  double cam_saturated_frac = 0.10;
  double cam_sharpness = 150.0;
  int radar_lost_points = 0;
  double cam_frozen_change = 0.2;   // mean |change| of block grey vs previous frame below this: frozen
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
                  bool frozen = false, bool radar_stream_lost = false);

// Mean absolute change of the block-grey grid against the previous frame [grey levels], from exact integer
// sums (bit-identical to rcf.monitor.FrameChange). Infinity for the first frame and after reset().
class FrameChange {
 public:
  double update(const std::uint8_t* rgb, int width, int height);
  void reset() { prev_.clear(); }

 private:
  std::vector<std::uint32_t> prev_;
};

class ModeStateMachine {
 public:
  ModeStateMachine(int enter_frames = 2, int exit_frames = 5) : enter_(enter_frames), exit_(exit_frames) {}
  Mode step(bool camera_lost, bool radar_lost, Mode frame_mode, bool camera_stream_lost = false,
           bool radar_stream_lost = false);
  Mode mode() const { return mode_; }

 private:
  int enter_, exit_;
  Mode mode_ = NOMINAL;
  int lost_cam_ = 0, lost_rad_ = 0, healthy_ = 0;
};

const char* modeName(Mode m);

}  // namespace rcf::monitor
