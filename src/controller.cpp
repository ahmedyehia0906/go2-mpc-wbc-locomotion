#include "loco/controller.hpp"
#include "loco/math.hpp"

namespace loco {
Controller::Controller(RobotModel& model, const ControllerParams& p)
    : model_(model), p_(p), refgen_(p.ref), foot_(p.foothold), swing_(p.swing_height), wbc_(p.wbc) {}

void Controller::start(const RobotState& x) {
  model_.update(x);
  if (p_.ref.height <= 0.0) {                  // auto: hold the base height at hand-over
    p_.ref.height = x.p.z();
    refgen_.setHeight(x.p.z());
  }
  refgen_.init(x);
  foot_.init(x, model_);
  yaw_prev_ = eulerZYX(x.quat).z();
  if (p_.use_mpc) mpc_ = std::make_unique<SrbdMpc>(p_.mpc, model_.mass(), model_.bodyInertia());
}

WbcOutput Controller::step(const RobotState& x, const Command& cmd, double dt) {
  model_.update(x);
  gait_.update(x.t, p_.mpc.N, p_.mpc.dt, gs_);
  ref_ = refgen_.update(x, cmd, dt);
  const Vec3 v_des = refgen_.velocityWorld();
  const double wz_des = refgen_.command().wz;
  foot_.update(x, v_des, wz_des, gs_, model_);
  sw_ = swing_.update(gs_, foot_.footholds());

  if (p_.use_mpc) {
    if (x.t - t_last_mpc_ >= 1.0 / p_.mpc_rate_hz - 1e-9) {
      t_last_mpc_ = x.t;
      const double yaw = unwrapYaw(eulerZYX(x.quat).z(), yaw_prev_);
      yaw_prev_ = yaw;
      const Vec13 x0 = srbdState(x, model_.com(), model_.comVel(), yaw);
      Eigen::MatrixXd X = refgen_.horizon(x, model_, p_.mpc.N, p_.mpc.dt);
      // Keep the reference yaw continuous with the unwrapped measured yaw
      for (int k = 0; k < X.cols(); ++k) X(2, k) = unwrapYaw(X(2, k), yaw);
      const auto feet = foot_.horizonFeet(x, v_des, wz_des, gs_, p_.mpc.dt);
      const MpcOutput out = mpc_->solve(x0, X, gs_.table, feet);
      ++mpc_solves_;
      mpc_us_ = out.solve_us;
      if (out.ok) f_ = out; else ++mpc_fails_;  // on failure retain previous valid forces
    }
    for (int i = 0; i < kLegs; ++i)             // never command contact force on a swinging foot
      if (!gs_.contact[i]) f_.f.segment<3>(3 * i).setZero();
  } else {
    int n = 0;
    for (int i = 0; i < kLegs; ++i) n += gs_.contact[i];
    f_.f.setZero();
    for (int i = 0; i < kLegs; ++i)
      if (gs_.contact[i] && n > 0) f_.f[3 * i + 2] = model_.mass() * 9.81 / n;
  }
  return wbc_.solve(model_, gs_, f_, ref_, sw_, x);
}
}  // namespace loco
