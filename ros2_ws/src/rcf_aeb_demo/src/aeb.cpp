#include "rcf_aeb_demo/aeb.hpp"

#include <algorithm>
#include <cmath>

namespace rcf::aeb {

namespace {
constexpr double kInf = std::numeric_limits<double>::infinity();
}

PathTtc pathTtc(const Target& t, double ego_v, double ego_w, const AebParams& p) {
  if (p.ignore_oncoming && t.vx < -p.oncoming_speed) return {kInf, 0.0};
  const double kappa = (p.curved_path && ego_v > p.min_speed_for_curvature) ? ego_w / ego_v : 0.0;
  const double lateral = t.y - 0.5 * kappa * t.x * t.x;
  const double gap = t.x - 0.5 * t.length - p.ego_front_x;
  const double rel_vx = t.vx - ego_v + ego_w * t.y;
  if (std::fabs(lateral) > p.corridor_half_width + 0.5 * t.width || gap < 0 || rel_vx >= -0.1) return {kInf, 0.0};
  return {gap / -rel_vx, gap > 0 ? rel_vx * rel_vx / (2.0 * gap) : kInf};
}

State Aeb::level(double ttc, double offset) const {
  if (ttc <= p_.ttc_full + offset) return FULL_BRAKE;
  if (ttc <= p_.ttc_partial + offset) return PARTIAL_BRAKE;
  if (ttc <= p_.ttc_fcw + offset) return FCW;
  return STANDBY;
}

Command Aeb::step(double t, double ego_v, double ego_w, const std::vector<Target>& targets, bool degraded) {
  std::uint32_t best_id = 0;
  double best_ttc = kInf, best_req = 0.0;
  for (const auto& tg : targets) {
    if (tg.existence < p_.min_existence) continue;
    const PathTtc r = pathTtc(tg, ego_v, ego_w, p_);
    if (r.ttc < best_ttc) {
      best_id = tg.track_id;
      best_ttc = r.ttc;
      best_req = r.required_decel;
    }
  }
  bool braking = state_ == PARTIAL_BRAKE || state_ == FULL_BRAKE;
  if (braking && ego_v <= p_.stop_speed) {
    state_ = STANDBY;
    esc_since_.reset();
    rel_since_.reset();
    braking = false;
  }
  if (!braking && ego_v < p_.min_speed) {
    state_ = OFF;
    esc_since_.reset();
    rel_since_.reset();
  } else {
    if (state_ == OFF) state_ = STANDBY;
    State up = level(best_ttc, 0.0);
    State hold = level(best_ttc, p_.hysteresis_s);
    if (degraded) {
      up = std::min(up, FCW);
      hold = std::min(hold, FCW);
    }
    if (up > state_) {
      rel_since_.reset();
      if (!esc_since_) esc_since_ = t;
      if (t - *esc_since_ >= p_.confirm_s) {
        state_ = up;
        esc_since_.reset();
      }
    } else {
      esc_since_.reset();
      const bool latched = state_ == FULL_BRAKE && !std::isinf(best_ttc);
      if (hold < state_ && !latched) {
        if (!rel_since_) rel_since_ = t;
        if (t - *rel_since_ >= p_.release_s) {
          state_ = state_ != FULL_BRAKE ? hold : STANDBY;
          rel_since_.reset();
        }
      } else {
        rel_since_.reset();
      }
    }
  }
  const double decel = state_ == PARTIAL_BRAKE ? p_.decel_partial : state_ == FULL_BRAKE ? p_.decel_full : 0.0;
  return {state_, best_id, best_ttc, best_req, decel};
}

}  // namespace rcf::aeb
