#include "rcf_tracker/ukf.hpp"

#include <cmath>

namespace rcf::track {

int Ukf::total_repairs = 0;

double wrap(double a) {
  const double r = std::fmod(a + M_PI, 2.0 * M_PI);
  return (r < 0 ? r + 2.0 * M_PI : r) - M_PI;   // = Python (a + pi) % (2 pi) - pi
}

Ukf::Ukf(const Eigen::VectorXd& x0, const Eigen::MatrixXd& P0, Fx fx, int angle_idx)
    : x(x0), P(P0), fx_(std::move(fx)), angle_(angle_idx) {
  const double n = static_cast<double>(x.size());
  const double alpha = 1.0, beta = 2.0, kappa = 0.0;
  const double lam = alpha * alpha * (n + kappa) - n;
  c_ = n + lam;
  const Eigen::Index m = 2 * x.size() + 1;
  wm_ = Eigen::VectorXd::Constant(m, 0.5 / c_);
  wc_ = wm_;
  wm_(0) = lam / c_;
  wc_(0) = lam / c_ + (1.0 - alpha * alpha + beta);
}

Eigen::MatrixXd Ukf::sigma() {
  const Eigen::Index n = x.size();
  Eigen::MatrixXd Ps = 0.5 * (P + P.transpose()) + 1e-9 * Eigen::MatrixXd::Identity(n, n);
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(Ps);
  if (es.eigenvalues().minCoeff() < 1e-9) {
    // indefinite after rounding: nearest PSD matrix; decided on eigenvalues like the Python reference,
    // so both repair in the same frames (a "Cholesky failed" test differs between numpy and Eigen)
    const Eigen::VectorXd w = es.eigenvalues().cwiseMax(1e-9);
    Ps = es.eigenvectors() * w.asDiagonal() * es.eigenvectors().transpose();
    P = Ps;
    ++repairs;
    ++total_repairs;
  }
  if (angle_ >= 0) {   // heading sigma points within +-90 deg (see the Python reference, _cap_angle)
    const double cap = (M_PI / 2) * (M_PI / 2) / c_;
    if (Ps(angle_, angle_) > cap) {
      const double f = std::sqrt(cap / Ps(angle_, angle_));
      Ps.row(angle_) *= f;
      Ps.col(angle_) *= f;
      P = Ps;
      ++angle_caps;
    }
  }
  const Eigen::LLT<Eigen::MatrixXd> llt(c_ * Ps);
  const Eigen::MatrixXd L = llt.matrixL();
  Eigen::MatrixXd pts(2 * n + 1, n);
  pts.row(0) = x.transpose();
  for (Eigen::Index i = 0; i < n; ++i) {
    pts.row(1 + i) = (x + L.col(i)).transpose();
    pts.row(1 + n + i) = (x - L.col(i)).transpose();
  }
  return pts;
}

Eigen::VectorXd Ukf::mean(const Eigen::MatrixXd& pts) const {
  Eigen::VectorXd m = pts.transpose() * wm_;
  if (angle_ >= 0) {
    const Eigen::VectorXd a = pts.col(angle_);
    m(angle_) = std::atan2(wm_.dot(a.array().sin().matrix()), wm_.dot(a.array().cos().matrix()));
  }
  return m;
}

Eigen::MatrixXd Ukf::diff(const Eigen::MatrixXd& pts, const Eigen::VectorXd& m) const {
  Eigen::MatrixXd d = pts.rowwise() - m.transpose();
  if (angle_ >= 0) {
    for (Eigen::Index i = 0; i < d.rows(); ++i) d(i, angle_) = wrap(d(i, angle_));
  }
  return d;
}

void Ukf::predict(double dt, const Eigen::MatrixXd& Q) {
  const Eigen::MatrixXd sp = sigma();
  Eigen::MatrixXd pts(sp.rows(), sp.cols());
  for (Eigen::Index i = 0; i < sp.rows(); ++i) pts.row(i) = fx_(sp.row(i).transpose(), dt).transpose();
  x = mean(pts);
  const Eigen::MatrixXd d = diff(pts, x);
  P = d.transpose() * wc_.asDiagonal() * d + Q;
}

void Ukf::innovation(const Eigen::MatrixXd& R, const Hx& hx, Eigen::VectorXd& zm, Eigen::MatrixXd& S,
                     Eigen::MatrixXd& Pxz) {
  const Eigen::MatrixXd pts = sigma();
  const Eigen::VectorXd z0 = hx(pts.row(0).transpose());
  Eigen::MatrixXd zs(pts.rows(), z0.size());
  for (Eigen::Index i = 0; i < pts.rows(); ++i) zs.row(i) = hx(pts.row(i).transpose()).transpose();
  zm = zs.transpose() * wm_;
  const Eigen::MatrixXd dz = zs.rowwise() - zm.transpose();
  const Eigen::MatrixXd dx = diff(pts, x);
  S = dz.transpose() * wc_.asDiagonal() * dz + R;
  Pxz = dx.transpose() * wc_.asDiagonal() * dz;
}

double Ukf::update(const Eigen::VectorXd& z, const Eigen::MatrixXd& R, const Hx& hx) {
  Eigen::VectorXd zm;
  Eigen::MatrixXd S, Pxz;
  innovation(R, hx, zm, S, Pxz);
  const Eigen::VectorXd y = z - zm;
  const Eigen::MatrixXd K = Pxz * S.inverse();
  x += K * y;
  if (angle_ >= 0) x(angle_) = wrap(x(angle_));
  P = P - K * S * K.transpose();
  P = 0.5 * (P + P.transpose());
  return y.dot(S.ldlt().solve(y));
}

Eigen::VectorXd ctrvF(const Eigen::VectorXd& s, double dt) {
  double px = s(0), py = s(1);
  const double v = s(2), yaw = s(3), w = s(4);
  if (std::fabs(w) > 1e-4) {
    px += v / w * (std::sin(yaw + w * dt) - std::sin(yaw));
    py += v / w * (std::cos(yaw) - std::cos(yaw + w * dt));
  } else {
    px += v * std::cos(yaw) * dt;
    py += v * std::sin(yaw) * dt;
  }
  Eigen::VectorXd o(5);
  o << px, py, v, wrap(yaw + w * dt), w;
  return o;
}

Eigen::MatrixXd ctrvQ(const Eigen::VectorXd& s, double dt, double sigma_a, double sigma_w) {
  const double c = std::cos(s(3)), si = std::sin(s(3));
  Eigen::Matrix<double, 5, 2> G;
  G << 0.5 * dt * dt * c, 0, 0.5 * dt * dt * si, 0, dt, 0, 0, 0.5 * dt * dt, 0, dt;
  const Eigen::Vector2d q(sigma_a * sigma_a, sigma_w * sigma_w);
  return G * q.asDiagonal() * G.transpose() + 1e-6 * Eigen::MatrixXd::Identity(5, 5);
}

Eigen::VectorXd ctrvH(const Eigen::VectorXd& s) {
  Eigen::VectorXd z(4);
  z << s(0), s(1), s(2) * std::cos(s(3)), s(2) * std::sin(s(3));
  return z;
}

Eigen::VectorXd cvF(const Eigen::VectorXd& s, double dt) {
  Eigen::VectorXd o(4);
  o << s(0) + s(2) * dt, s(1) + s(3) * dt, s(2), s(3);
  return o;
}

Eigen::MatrixXd cvQ(double dt, double sigma_a) {
  Eigen::Matrix<double, 4, 2> g;
  g << 0.5 * dt * dt, 0, 0, 0.5 * dt * dt, dt, 0, 0, dt;
  return g * (sigma_a * sigma_a) * g.transpose() + 1e-6 * Eigen::MatrixXd::Identity(4, 4);
}

Eigen::VectorXd cvH(const Eigen::VectorXd& s) { return s.head(4); }

}  // namespace rcf::track
