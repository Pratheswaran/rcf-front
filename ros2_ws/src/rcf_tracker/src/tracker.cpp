#include "rcf_tracker/tracker.hpp"

#include <algorithm>
#include <cmath>
#include <set>

#include "rcf_tracker/hungarian.hpp"

namespace rcf::track {
namespace {

double logitOf(double score) {
  return std::log(std::max(score, 1e-3) / std::max(1.0 - score, 1e-3));
}

Eigen::MatrixXd measNoise(const Det& d) {
  Eigen::Vector4d r(d.pos_var, d.pos_var, d.vel_var, d.vel_var);
  return r.asDiagonal();
}

constexpr int kCvClass = 2;   // pedestrians

}  // namespace

Track::Track(const Det& d, double t0, std::uint32_t id_)
    : id(id_), cls(d.cls), cv(d.cls == kCvClass), t(t0), length(d.length), width(d.width), height(d.height),
      box_yaw(d.yaw), logit(logitOf(d.score)) {
  if (cv) {
    Eigen::Vector4d x(d.x, d.y, d.vx, d.vy);
    Eigen::Vector4d pd(d.pos_var, d.pos_var, d.vel_var + 1.0, d.vel_var + 1.0);
    kf = std::make_unique<Ukf>(x, Eigen::MatrixXd(pd.asDiagonal()), cvF);
  } else {
    const double speed = std::hypot(d.vx, d.vy);
    const double yaw = speed > 1.0 ? std::atan2(d.vy, d.vx) : d.yaw;
    Eigen::VectorXd x(5), pd(5);
    x << d.x, d.y, speed, yaw, 0.0;
    pd << d.pos_var, d.pos_var, d.vel_var + 1.0, speed > 1.0 ? 0.5 : 1.5, 0.3;
    kf = std::make_unique<Ukf>(x, Eigen::MatrixXd(pd.asDiagonal()), ctrvF, 3);
  }
}

Ukf::Hx Track::h() const { return cv ? Ukf::Hx(cvH) : Ukf::Hx(ctrvH); }

void Track::predict(double t1, const TrackerParams& p) {
  const double dt = t1 - t;
  if (dt > 0) {
    const auto c = static_cast<size_t>(cls);
    const Eigen::MatrixXd Q = cv ? cvQ(dt, p.sigma_a[c]) : ctrvQ(kf->x, dt, p.sigma_a[c], p.sigma_w[c]);
    kf->predict(dt, Q);
    t = t1;
  }
}

double Track::positionGateDistance(const Det& d) {
  Eigen::VectorXd zm;
  Eigen::MatrixXd S, Pxz;
  kf->innovation(measNoise(d), h(), zm, S, Pxz);
  const Eigen::Vector2d y(d.x - zm(0), d.y - zm(1));
  const Eigen::Matrix2d S2 = S.topLeftCorner<2, 2>();
  return y.dot(S2.ldlt().solve(y));
}

void Track::update(const Det& d) {
  kf->update(Eigen::Vector4d(d.x, d.y, d.vx, d.vy), measNoise(d), h());
  length = d.length;
  width = d.width;
  height = d.height;
  box_yaw = d.yaw;
  ++hits;
  misses = 0;
  ++age;
  logit = std::clamp(logit + logitOf(d.score), -10.0, 10.0);
}

void Track::miss(const TrackerParams& p) {
  ++misses;
  ++age;
  logit = std::clamp(logit - p.miss_penalty, -10.0, 10.0);
}

double Track::existence() const { return 1.0 / (1.0 + std::exp(-logit)); }

Eigen::Vector2d Track::velocity() const {
  if (cv) return kf->x.segment<2>(2);
  return Eigen::Vector2d(kf->x(2) * std::cos(kf->x(3)), kf->x(2) * std::sin(kf->x(3)));
}

const std::vector<Track>& Tracker::step(double t, const std::vector<Det>& dets) {
  for (auto& tr : tracks_) tr.predict(t, p_);
  std::set<size_t> matched_t, matched_d;
  for (int c = 0; c < 4; ++c) {
    std::vector<size_t> ti, di;
    for (size_t i = 0; i < tracks_.size(); ++i)
      if (tracks_[i].cls == c) ti.push_back(i);
    for (size_t j = 0; j < dets.size(); ++j)
      if (dets[j].cls == c) di.push_back(j);
    if (ti.empty() || di.empty()) continue;
    Eigen::MatrixXd cost = Eigen::MatrixXd::Constant(static_cast<Eigen::Index>(ti.size()),
                                                     static_cast<Eigen::Index>(di.size()), 1e6);
    for (size_t a = 0; a < ti.size(); ++a) {
      for (size_t b = 0; b < di.size(); ++b) {
        const double m = tracks_[ti[a]].positionGateDistance(dets[di[b]]);
        if (m <= p_.gate) cost(static_cast<Eigen::Index>(a), static_cast<Eigen::Index>(b)) = m;
      }
    }
    for (const auto& [a, b] : linearSumAssignment(cost)) {
      if (cost(a, b) < 1e6) {
        tracks_[ti[static_cast<size_t>(a)]].update(dets[di[static_cast<size_t>(b)]]);
        matched_t.insert(ti[static_cast<size_t>(a)]);
        matched_d.insert(di[static_cast<size_t>(b)]);
      }
    }
  }
  for (size_t i = 0; i < tracks_.size(); ++i) {
    Track& tr = tracks_[i];
    if (!matched_t.count(i)) tr.miss(p_);
    if (!tr.confirmed && tr.hits >= p_.confirm_hits && tr.age <= p_.confirm_window) tr.confirmed = true;
  }
  std::vector<Track> kept;
  for (auto& tr : tracks_) {
    const int max_m = tr.confirmed ? p_.max_misses_confirmed : p_.max_misses_tentative;
    if (tr.misses <= max_m && (tr.confirmed || tr.age <= p_.confirm_window)) kept.push_back(std::move(tr));
  }
  tracks_ = std::move(kept);
  for (size_t j = 0; j < dets.size(); ++j) {
    if (matched_d.count(j)) continue;
    Track tr(dets[j], t, next_id_++);
    tr.confirmed = tr.hits >= p_.confirm_hits;
    tracks_.push_back(std::move(tr));
  }
  return tracks_;
}

double timeToCollision(double rel_x, double rel_y, double rel_vx, double length, double width, double ego_front_x,
                       double corridor_half_width) {
  const double gap = rel_x - 0.5 * length - ego_front_x;
  if (std::fabs(rel_y) > corridor_half_width + 0.5 * width || rel_vx >= -0.1 || gap < 0)
    return std::numeric_limits<double>::infinity();
  return gap / -rel_vx;
}

}  // namespace rcf::track
