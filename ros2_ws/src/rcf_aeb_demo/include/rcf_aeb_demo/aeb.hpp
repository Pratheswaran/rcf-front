// AEB demo consumer: staged forward-collision warning and braking from tracked objects.
// C++ port of perception/rcf/aeb (same logic and arithmetic; checked frame by frame on replay).
// A demonstration consumer of the perception output, NOT a production AEB: thresholds are demo values,
// no driver-override logic, no brake-system model. See the Python module docstring for the full logic.
#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace rcf::aeb {

enum State : std::uint8_t { OFF = 0, STANDBY = 1, FCW = 2, PARTIAL_BRAKE = 3, FULL_BRAKE = 4 };

struct AebParams {
  double min_speed = 2.8;            // m/s: no new activation below (10 km/h)
  double stop_speed = 0.3;           // m/s: braking ends
  double ttc_fcw = 2.6, ttc_partial = 1.6, ttc_full = 1.0;   // s
  double hysteresis_s = 0.3;         // s added to thresholds for de-escalation
  double confirm_s = 0.15;           // s a stage must be requested before it is entered
  double release_s = 0.3;            // s a lower stage must be requested before it is entered
  double decel_partial = 4.0, decel_full = 9.0;              // m/s^2
  double min_existence = 0.5;
  double ego_front_x = 3.4;          // m, base_link (rear axle) to front bumper
  double corridor_half_width = 1.0;  // m
  bool curved_path = true;
  double min_speed_for_curvature = 1.0;
  // ignore oncoming objects (ground velocity towards the ego faster than oncoming_speed): head-on is out of scope
  // (FMVSS 127: lead-vehicle and pedestrian scenarios). Week 10 campaign: 2 of 3 nuisance activations were oncoming
  // cars reached by the curved path. Trade-off: no reaction to head-on threats.
  bool ignore_oncoming = true;
  double oncoming_speed = 2.0;   // m/s
  // required-deceleration staging (Week 12, ADR-0021): also enter FCW / FULL_BRAKE when the deceleration needed to
  // stop safety_gap short of the object after latency_s reaches req_fcw / req_full (fixed TTC scales linearly with
  // speed, stopping distance with its square: the TTC-only logic collided from 50 km/h in the CARLA SIL sweep)
  bool use_required_decel = true;    // default since ADR-0021
  double latency_s = 0.5;            // s: confirmation + one frame + brake build-up allowance
  double safety_gap = 1.5;           // m
  double req_fcw = 3.0, req_full = 6.0;   // m/s^2
  double req_release_factor = 0.8;   // de-escalation below threshold x factor
};

struct Target {
  std::uint32_t track_id;
  double x, y, vx, vy, length, width, existence;   // base_link, velocity over ground
};

struct Command {
  State state;
  std::uint32_t target_id;   // 0 = none
  double ttc;                // +inf if none
  double required_decel;
  double requested_decel;
};

struct PathTtc {
  double ttc, required_decel, required_decel_eff;
};

// TTC, required deceleration and effective required deceleration (after latency and safety gap) of one object
// along the ego path ({inf, 0, 0} if not in path / not closing).
PathTtc pathTtc(const Target& t, double ego_v, double ego_w, const AebParams& p);

class Aeb {
 public:
  explicit Aeb(AebParams p = {}) : p_(p) {}
  Command step(double t, double ego_v, double ego_w, const std::vector<Target>& targets, bool degraded = false);
  State state() const { return state_; }
  const AebParams& params() const { return p_; }

 private:
  State level(double ttc, double req_eff, double offset, double factor) const;
  AebParams p_;
  State state_ = OFF;
  std::optional<double> esc_since_, rel_since_;
};

}  // namespace rcf::aeb
