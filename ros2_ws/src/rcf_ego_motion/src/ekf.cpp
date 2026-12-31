#include "rcf_ego_motion/ekf.hpp"

#include <cmath>

namespace rcf::ego {

SpeedYawEkf::SpeedYawEkf(const EkfNoise& noise, double v0)
    : n_(noise), p_(Eigen::Vector4d(1.0, 0.1, 1.0, 0.01 * 0.01).asDiagonal()) {
  x_ << v0, 0.0, 0.0, 0.0;
}

void SpeedYawEkf::predict(double dt) {
  if (dt <= 0) return;
  Eigen::Matrix4d f = Eigen::Matrix4d::Identity();
  f(0, 2) = dt;
  x_ = f * x_;
  Eigen::Matrix4d q = Eigen::Matrix4d::Zero();
  const double j2 = n_.accel_jerk * n_.accel_jerk;
  q(0, 0) = j2 * dt * dt * dt / 3.0;  // constant-acceleration block for [v, a] driven by white jerk
  q(0, 2) = q(2, 0) = j2 * dt * dt / 2.0;
  q(2, 2) = j2 * dt;
  q(1, 1) = n_.yaw_acc * n_.yaw_acc * dt;
  q(3, 3) = n_.bias_walk * n_.bias_walk * dt;
  p_ = f * p_ * f.transpose() + q;
}

bool SpeedYawEkf::update(double z, double h, const Eigen::Vector4d& H, double sigma) {
  const double s = H.dot(p_ * H) + sigma * sigma;
  const double innov = z - h;
  if (innov * innov / s > n_.gate * n_.gate) return false;  // outlier rejection (Mahalanobis gate)
  const Eigen::Vector4d k = p_ * H / s;
  x_ += k * innov;
  const Eigen::Matrix4d ikh = Eigen::Matrix4d::Identity() - k * H.transpose();
  p_ = ikh * p_ * ikh.transpose() + k * k.transpose() * (sigma * sigma);  // Joseph form
  return true;
}

bool SpeedYawEkf::updateWheel(double v) { return update(v, x_(0), Eigen::Vector4d(1, 0, 0, 0), n_.wheel); }

bool SpeedYawEkf::updateImu(double r) {
  return update(r, x_(1) + x_(3), Eigen::Vector4d(0, 1, 0, 1), n_.imu);
}

bool SpeedYawEkf::updateBicycle(double kappa) {
  return update(0.0, x_(1) - kappa * x_(0), Eigen::Vector4d(-kappa, 1, 0, 0), n_.bicycle);
}

bool EkfStream::process(const MeasEvent& e, EkfOutput* out) {
  const bool enabled = (e.kind == MeasKind::kWheel && use_.wheel) || (e.kind == MeasKind::kImu && use_.imu) ||
                       (e.kind == MeasKind::kBicycle && use_.bicycle);
  if (!enabled || !std::isfinite(e.value)) return false;
  if (!started_) {
    if (e.kind != MeasKind::kWheel) return false;  // wait for the first wheel speed (see ekf.py)
    ekf_.setSpeed(e.value, noise_.wheel * noise_.wheel);
    t_prev_ = e.t;
    started_ = true;
  } else {
    ekf_.predict(e.t - t_prev_);
    t_prev_ = e.t;
    switch (e.kind) {
      case MeasKind::kWheel: ekf_.updateWheel(e.value); break;
      case MeasKind::kImu: ekf_.updateImu(e.value); break;
      case MeasKind::kBicycle: ekf_.updateBicycle(e.value); break;
    }
  }
  if (out != nullptr) *out = {e.t, ekf_.state(), ekf_.covariance().diagonal().cwiseSqrt()};
  return true;
}

std::vector<EkfOutput> runEkf(const std::vector<MeasEvent>& events, const EkfNoise& noise, EkfUse use) {
  EkfStream stream(noise, use);
  std::vector<EkfOutput> out;
  EkfOutput o{};
  for (const auto& e : events) {
    if (stream.process(e, &o)) out.push_back(o);
  }
  return out;
}

}  // namespace rcf::ego
