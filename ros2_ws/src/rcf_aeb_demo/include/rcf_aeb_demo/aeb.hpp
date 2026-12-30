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
  double ttc, required_decel;
};

// TTC and required deceleration of one object along the ego path ({inf, 0} if not in path / not closing).
PathTtc pathTtc(const Target& t, double ego_v, double ego_w, const AebParams& p);

class Aeb {
 public:
  explicit Aeb(AebParams p = {}) : p_(p) {}
  Command step(double t, double ego_v, double ego_w, const std::vector<Target>& targets, bool degraded = false);
  State state() const { return state_; }
  const AebParams& params() const { return p_; }

 private:
  State level(double ttc, double offset) const;
  AebParams p_;
  State state_ = OFF;
  std::optional<double> esc_since_, rel_since_;
};

}  // namespace rcf::aeb
