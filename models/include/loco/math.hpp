#pragma once
// Small pure math helpers (the C++ port of the math refresher drills).
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>

namespace loco {

inline Eigen::Matrix3d skew(const Eigen::Vector3d& a) {
  Eigen::Matrix3d S;
  S << 0, -a.z(), a.y(),
       a.z(), 0, -a.x(),
       -a.y(), a.x(), 0;
  return S;
}

// Quaternion exponential of a rotation half-vector phi = 0.5 * omega * dt.
inline Eigen::Quaterniond quatExp(const Eigen::Vector3d& phi) {
  const double a = phi.norm();
  if (a < 1e-12) return Eigen::Quaterniond(1.0, phi.x(), phi.y(), phi.z()).normalized();
  const Eigen::Vector3d v = (std::sin(a) / a) * phi;
  return Eigen::Quaterniond(std::cos(a), v.x(), v.y(), v.z());  // (w, x, y, z)
}

// Rotation vector (axis * angle, world frame) that takes q to q_ref, the short way round.
inline Eigen::Vector3d quatError(const Eigen::Quaterniond& q_ref, const Eigen::Quaterniond& q) {
  Eigen::Quaterniond e = q_ref * q.conjugate();
  if (e.w() < 0) e.coeffs() *= -1.0;
  const double s = e.vec().norm();
  if (s < 1e-12) return 2.0 * e.vec();
  const double angle = 2.0 * std::atan2(s, e.w());
  return angle * e.vec() / s;
}

// ZYX Euler angles, returned as (roll, pitch, yaw).
inline Eigen::Vector3d eulerZYX(const Eigen::Quaterniond& q) {
  const Eigen::Matrix3d R = q.toRotationMatrix();
  const double pitch = std::asin(std::clamp(-R(2, 0), -1.0, 1.0));
  return {std::atan2(R(2, 1), R(2, 2)), pitch, std::atan2(R(1, 0), R(0, 0))};
}

inline double unwrapYaw(double yaw, double prev) {
  return prev + std::remainder(yaw - prev, 2.0 * M_PI);
}

inline Eigen::Matrix3d rotZ(double yaw) {
  return Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
}

}  // namespace loco
