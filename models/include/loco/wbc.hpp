#pragma once
// Whole-body QP: find joint accelerations and contact forces, then torques.
#include <proxsuite/proxqp/dense/dense.hpp>
#include "loco/robot_model.hpp"
#include "loco/types.hpp"

namespace loco {
struct WbcParams {
  double mu = 0.6, fz_max = 200.0;
  double w_rot = 100.0, w_force = 1.0, w_swing = 100.0, eps = 1e-4;
  double w_contact = 0.0;   // 0: stance feet held by a hard equality; > 0: soft, as a weighted task
  Vec3 w_pos{10.0, 10.0, 100.0};
  double kp_rot = 300.0, kd_rot = 30.0, kp_pos = 100.0, kd_pos = 20.0;
  double kp_swing = 400.0, kd_swing = 40.0;
  Vec12 tau_max = Vec12::Constant(23.7);   // set from the simulator at start-up
};

class WholeBodyQP {
 public:
  explicit WholeBodyQP(const WbcParams& p);
  WbcOutput solve(RobotModel& m, const GaitState& g, const MpcOutput& f_ref, const BaseRef& ref,
                  const SwingRef& sw, const RobotState& x);
  static constexpr int kVars = 30, kEq = 18, kIneq = 32;

 private:
  WbcParams p_;
  proxsuite::proxqp::dense::QP<double> qp_;
  bool initialized_ = false;
  Vec12 last_tau_ = Vec12::Zero();
};
}  // namespace loco
