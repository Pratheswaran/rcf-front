#include "rcf_tracker/frames.hpp"

#include <cmath>

#include "rcf_tracker/ukf.hpp"

namespace rcf::track {

namespace {
Eigen::Matrix2d rot(double yaw) {
  const double c = std::cos(yaw), s = std::sin(yaw);
  Eigen::Matrix2d R;
  R << c, -s, s, c;
  return R;
}
}  // namespace

Det detToWorld(const Det& d, const EgoPose& p) {
  const Eigen::Matrix2d R = rot(p.yaw);
  const Eigen::Vector2d pos = R * Eigen::Vector2d(d.x, d.y) + Eigen::Vector2d(p.x, p.y);
  const Eigen::Vector2d vel = R * Eigen::Vector2d(d.vx, d.vy);
  Det w = d;
  w.x = pos(0);
  w.y = pos(1);
  w.vx = vel(0);
  w.vy = vel(1);
  w.yaw = d.yaw + p.yaw;
  return w;
}

Eigen::Matrix2d velocityCovariance(const Track& tr) {
  const Eigen::VectorXd& x = tr.kf->x;
  const Eigen::MatrixXd& P = tr.kf->P;
  if (tr.cv) return P.block<2, 2>(2, 2);
  const double c = std::cos(x(3)), s = std::sin(x(3)), v = x(2);
  Eigen::Matrix2d J;
  J << c, -v * s, s, v * c;
  return J * P.block<2, 2>(2, 2) * J.transpose();
}

TrackOut trackToBase(const Track& tr, const EgoPose& p, double ego_v, double ego_yaw_rate, const TtcParams& ttc) {
  const Eigen::Matrix2d R = rot(p.yaw);
  const Eigen::Vector2d r = R.transpose() * (tr.position() - Eigen::Vector2d(p.x, p.y));
  const Eigen::Vector2d v = R.transpose() * tr.velocity();
  TrackOut o;
  o.id = tr.id;
  o.cls = tr.cls;
  o.confirmed = tr.confirmed;
  o.age = tr.age;
  o.existence = tr.existence();
  o.x = r(0);
  o.y = r(1);
  o.yaw = wrap(tr.box_yaw - p.yaw);
  o.vx = v(0);
  o.vy = v(1);
  o.yaw_rate = tr.yawRate();
  o.length = tr.length;
  o.width = tr.width;
  o.height = tr.height;
  o.pos_cov = R.transpose() * tr.kf->P.block<2, 2>(0, 0) * R;
  o.vel_cov = R.transpose() * velocityCovariance(tr) * R;
  const double rel_vx = v(0) - ego_v + ego_yaw_rate * r(1);
  o.ttc = timeToCollision(r(0), r(1), rel_vx, tr.length, tr.width, ttc.ego_front_x, ttc.corridor_half_width);
  return o;
}

}  // namespace rcf::track
