#include "rcf_ego_motion/radar_ego.hpp"

#include <algorithm>
#include <cmath>
#include <random>

namespace rcf::ego {

int RansacResult::n_inliers() const {
  return static_cast<int>(std::count(inliers.begin(), inliers.end(), true));
}

RadialGeometry radialGeometry(const Eigen::VectorXd& x, const Eigen::VectorXd& y,
                              const Eigen::VectorXd& vx, const Eigen::VectorXd& vy) {
  const Eigen::Index n = x.size();
  RadialGeometry g{Eigen::MatrixX2d(n, 2), Eigen::VectorXd(n)};
  for (Eigen::Index i = 0; i < n; ++i) {
    double r = std::hypot(x(i), y(i));
    if (!(r > 1e-6)) r = 1e-6;
    g.u(i, 0) = x(i) / r;
    g.u(i, 1) = y(i) / r;
    g.vr(i) = g.u(i, 0) * vx(i) + g.u(i, 1) * vy(i);
  }
  return g;
}

Eigen::Vector2d fitSensorVelocity(const Eigen::MatrixX2d& u, const Eigen::VectorXd& vr,
                                  const std::vector<bool>& mask) {
  const Eigen::Index m = std::count(mask.begin(), mask.end(), true);
  Eigen::MatrixX2d a(m, 2);
  Eigen::VectorXd b(m);
  for (Eigen::Index i = 0, k = 0; i < u.rows(); ++i) {
    if (!mask[static_cast<std::size_t>(i)]) continue;
    a.row(k) = -u.row(i);
    b(k++) = vr(i);
  }
  return a.colPivHouseholderQr().solve(b);
}

namespace {

std::vector<bool> inlierMask(const Eigen::MatrixX2d& u, const Eigen::VectorXd& vr, const Eigen::Vector2d& v,
                             double threshold) {
  std::vector<bool> m(static_cast<std::size_t>(vr.size()));
  for (Eigen::Index i = 0; i < vr.size(); ++i) {
    m[static_cast<std::size_t>(i)] = std::abs(vr(i) + (u(i, 0) * v(0) + u(i, 1) * v(1))) < threshold;
  }
  return m;
}

int countTrue(const std::vector<bool>& m) { return static_cast<int>(std::count(m.begin(), m.end(), true)); }

}  // namespace

RansacResult ransacSensorVelocity(const Eigen::MatrixX2d& u, const Eigen::VectorXd& vr, const RansacParams& p,
                                  const std::optional<IndexPairs>& replay, std::uint32_t seed) {
  const int n = static_cast<int>(vr.size());
  RansacResult res;
  res.inliers.assign(static_cast<std::size_t>(n), false);
  if (n < std::max(2, p.min_inliers)) return res;

  std::mt19937 gen(seed);
  std::uniform_int_distribution<int> pick(0, n - 1);
  const int iterations = replay ? static_cast<int>(replay->size()) : p.iterations;
  std::vector<bool> best(static_cast<std::size_t>(n), false);
  int best_count = 0;
  for (int it = 0; it < iterations; ++it) {
    int i, j;
    if (replay) {
      std::tie(i, j) = (*replay)[static_cast<std::size_t>(it)];
    } else {
      i = pick(gen);
      do { j = pick(gen); } while (j == i);
    }
    Eigen::Matrix2d a;
    a.row(0) = -u.row(i);
    a.row(1) = -u.row(j);
    if (std::abs(a.determinant()) < 0.05) continue;  // nearly the same direction: ill-conditioned pair
    const Eigen::Vector2d v = a.partialPivLu().solve(Eigen::Vector2d(vr(i), vr(j)));
    std::vector<bool> inl = inlierMask(u, vr, v, p.threshold);
    const int c = countTrue(inl);
    if (c > best_count) {
      best = std::move(inl);
      best_count = c;
    }
  }
  if (best_count < p.min_inliers || static_cast<double>(best_count) / n < p.min_inlier_ratio) {
    res.inliers = best;
    return res;
  }
  Eigen::Vector2d v = fitSensorVelocity(u, vr, best);
  best = inlierMask(u, vr, v, p.threshold);  // final inliers from the refined fit
  res.v_s = fitSensorVelocity(u, vr, best);
  res.inliers = best;
  res.valid = true;
  return res;
}

Eigen::Vector2d sensorToEgoVelocity(const Eigen::Vector2d& v, const Eigen::Vector2d& mount, double yaw_rate) {
  return {v(0) + yaw_rate * mount(1), v(1) - yaw_rate * mount(0)};
}

Eigen::VectorXd compensateRadial(const Eigen::MatrixX2d& u, const Eigen::VectorXd& vr, const Eigen::Vector2d& v_s) {
  return vr + u * v_s;
}

}  // namespace rcf::ego
