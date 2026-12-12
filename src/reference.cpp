#include "loco/reference.hpp"
#include <algorithm>
#include "loco/math.hpp"

namespace loco {
namespace {
double rampTo(double cur, double target, double rate, double dt) {
  return cur + std::clamp(target - cur, -rate * dt, rate * dt);
}
}  // namespace

void ReferenceGen::init(const RobotState& x) {
  pos_ = x.p;
  yaw_ = eulerZYX(x.quat).z();
  yaw_prev_meas_ = yaw_meas_unwrapped_ = yaw_;
  cmd_ = Command{};
}

Vec3 ReferenceGen::velocityWorld() const { return rotZ(yaw_) * Vec3(cmd_.vx, cmd_.vy, 0.0); }

BaseRef ReferenceGen::update(const RobotState& x, const Command& target, double dt) {
  cmd_.vx = rampTo(cmd_.vx, target.vx, prm_.ramp_lin, dt);
  cmd_.vy = rampTo(cmd_.vy, target.vy, prm_.ramp_lin, dt);
  cmd_.wz = rampTo(cmd_.wz, target.wz, prm_.ramp_ang, dt);

  // measured yaw, unwrapped so it never jumps by 2*pi
  yaw_meas_unwrapped_ = unwrapYaw(eulerZYX(x.quat).z(), yaw_prev_meas_);
  yaw_prev_meas_ = yaw_meas_unwrapped_;

  yaw_ += cmd_.wz * dt;
  yaw_ = yaw_meas_unwrapped_ + std::clamp(yaw_ - yaw_meas_unwrapped_, -prm_.max_yaw_err, prm_.max_yaw_err);
  const Vec3 v = velocityWorld();
  pos_ += v * dt;
  Vec3 e = pos_ - x.p;                                  // keep the reference near the robot (after a push)
  e.z() = 0.0;
  if (e.norm() > prm_.max_pos_err) pos_ = x.p + e * (prm_.max_pos_err / e.norm());

  BaseRef r;
  r.p = Vec3(pos_.x(), pos_.y(), prm_.height);
  r.v = v;
  r.R = rotZ(yaw_);
  r.omega = Vec3(0.0, 0.0, cmd_.wz);
  return r;
}

Eigen::MatrixXd ReferenceGen::horizon(const RobotState& x, const RobotModel& m, int N, double dt_mpc) const {
  // The MPC tracks the CoM, so shift the base reference by the current base->CoM offset (heading frame).
  const Vec3 off_h = rotZ(yaw_).transpose() * (m.com() - x.p);
  Eigen::MatrixXd X(13, N);
  Vec3 p(pos_.x(), pos_.y(), prm_.height);
  double yaw = yaw_;
  for (int k = 0; k < N; ++k) {
    yaw += cmd_.wz * dt_mpc;
    const Vec3 v = rotZ(yaw) * Vec3(cmd_.vx, cmd_.vy, 0.0);
    p += v * dt_mpc;
    const Vec3 c = p + rotZ(yaw) * off_h;
    X.col(k) << 0.0, 0.0, yaw, c.x(), c.y(), c.z(), 0.0, 0.0, cmd_.wz, v.x(), v.y(), 0.0, 9.81;
  }
  return X;
}
}  // namespace loco
