// Unscented Kalman filter and motion models (C++ port of perception/rcf/track/ukf.py, ADR-0007).
//
// Additive-noise UKF with Van der Merwe sigma points (alpha 1, beta 2, kappa 0). States (planar, world frame):
//   CTRV [x, y, v, yaw, yaw_rate]  vehicles, cyclists      CV [x, y, vx, vy]  pedestrians
// If rounding makes the covariance indefinite, it is repaired with the nearest PSD matrix (counted).
#pragma once

#include <Eigen/Dense>

#include <functional>

namespace rcf::track {

double wrap(double a);

class Ukf {
 public:
  using Fx = std::function<Eigen::VectorXd(const Eigen::VectorXd&, double)>;
  using Hx = std::function<Eigen::VectorXd(const Eigen::VectorXd&)>;

  Ukf(const Eigen::VectorXd& x, const Eigen::MatrixXd& P, Fx fx, int angle_idx = -1);

  void predict(double dt, const Eigen::MatrixXd& Q);
  // Predicted measurement zm, innovation covariance S, cross covariance Pxz (no state change).
  void innovation(const Eigen::MatrixXd& R, const Hx& hx, Eigen::VectorXd& zm, Eigen::MatrixXd& S,
                  Eigen::MatrixXd& Pxz);
  // Measurement update; returns the squared Mahalanobis distance of the innovation.
  double update(const Eigen::VectorXd& z, const Eigen::MatrixXd& R, const Hx& hx);

  Eigen::VectorXd x;
  Eigen::MatrixXd P;
  int repairs = 0;
  int angle_caps = 0;   // heading variance capped (sigma points within +-90 deg)
  static int total_repairs;

 private:
  Eigen::MatrixXd sigma();
  Eigen::VectorXd mean(const Eigen::MatrixXd& pts) const;   // rows = points
  Eigen::MatrixXd diff(const Eigen::MatrixXd& pts, const Eigen::VectorXd& m) const;

  Fx fx_;
  int angle_;
  double c_;
  Eigen::VectorXd wm_, wc_;
};

Eigen::VectorXd ctrvF(const Eigen::VectorXd& s, double dt);
Eigen::MatrixXd ctrvQ(const Eigen::VectorXd& s, double dt, double sigma_a, double sigma_w);
Eigen::VectorXd ctrvH(const Eigen::VectorXd& s);
Eigen::VectorXd cvF(const Eigen::VectorXd& s, double dt);
Eigen::MatrixXd cvQ(double dt, double sigma_a);
Eigen::VectorXd cvH(const Eigen::VectorXd& s);

}  // namespace rcf::track
