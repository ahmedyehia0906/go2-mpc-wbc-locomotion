#include "loco/wbc.hpp"
#include "loco/math.hpp"

namespace loco {
using proxsuite::proxqp::InitialGuessStatus;
using proxsuite::proxqp::QPSolverOutput;

WholeBodyQP::WholeBodyQP(const WbcParams& p) : p_(p), qp_(kVars, kEq, kIneq) {
  qp_.settings.eps_abs = 1e-6;
  qp_.settings.verbose = false;
  // ProxQP's default infeasibility thresholds (1e-4) are loose for this problem's scaling and
  // flag feasible QPs as infeasible right after touchdown. The QP is always feasible
  // (lambda = 0 plus forward dynamics satisfies every constraint), so tighten them.
  qp_.settings.eps_primal_inf = 1e-9;
  qp_.settings.eps_dual_inf = 1e-9;
  qp_.settings.initial_guess = InitialGuessStatus::WARM_START_WITH_PREVIOUS_RESULT;
}

WbcOutput WholeBodyQP::solve(RobotModel& m, const GaitState& g, const MpcOutput& f_ref,
                             const BaseRef& ref, const SwingRef& sw, const RobotState& x) {
  constexpr int nv = 18;
  const Eigen::MatrixXd& M = m.M();
  const Eigen::VectorXd& h = m.h();

  // Stacked foot Jacobians (12 x 18) and drift terms J̇v (12)
  Eigen::MatrixXd Jc(12, nv);
  Eigen::VectorXd Jdv(12);
  for (int i = 0; i < 4; ++i) {
    Jc.middleRows<3>(3 * i) = m.footJacobian(i);
    Jdv.segment<3>(3 * i) = m.footJdotV(i);
  }

  // ---- cost: 0.5 y'Hy + g'y with y = [vdot (18); lambda (12)] ----
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(kVars, kVars);
  Eigen::VectorXd gv = Eigen::VectorXd::Zero(kVars);
  auto addTask = [&](const Eigen::MatrixXd& J, const Eigen::VectorXd& Jdot_v, const Eigen::VectorXd& a_des,
                     const Eigen::VectorXd& w) {
    // w_i * || J_i vdot + Jdot_v_i - a_des_i ||^2, row by row
    const Eigen::MatrixXd WJ = w.asDiagonal() * J;
    H.topLeftCorner(nv, nv) += J.transpose() * WJ;
    gv.head(nv) += WJ.transpose() * (Jdot_v - a_des);
  };

  const Eigen::Matrix<double, 6, Eigen::Dynamic> Jb = m.baseJacobian();
  const Eigen::Matrix<double, 6, 1> Jbdv = m.baseJdotV();
  const Vec3 a_lin = ref.a + p_.kp_pos * (ref.p - x.p) + p_.kd_pos * (ref.v - x.v);
  const Vec3 e_rot = quatError(Eigen::Quaterniond(ref.R), x.quat);
  const Vec3 a_ang = ref.domega + p_.kp_rot * e_rot + p_.kd_rot * (ref.omega - x.omega);
  addTask(Jb.topRows<3>(), Jbdv.head<3>(), a_lin, p_.w_pos);
  addTask(Jb.bottomRows<3>(), Jbdv.tail<3>(), a_ang, Vec3::Constant(p_.w_rot));
  for (int i = 0; i < 4; ++i) {
    if (g.contact[i]) continue;
    const Vec3 a = sw.a[i] + p_.kp_swing * (sw.p[i] - m.footPos(i)) + p_.kd_swing * (sw.v[i] - m.footVel(i));
    addTask(Jc.middleRows<3>(3 * i), Jdv.segment<3>(3 * i), a, Vec3::Constant(p_.w_swing));
  }
  H.bottomRightCorner(12, 12).diagonal().array() += p_.w_force;   // track the reference forces
  gv.tail(12) -= p_.w_force * f_ref.f;
  H.topLeftCorner(nv, nv).diagonal().array() += p_.eps;            // keep H positive definite

  // ---- equalities A y = b ----
  Eigen::MatrixXd A = Eigen::MatrixXd::Zero(kEq, kVars);
  Eigen::VectorXd b = Eigen::VectorXd::Zero(kEq);
  A.block(0, 0, 6, nv) = M.topRows(6);                             // floating-base rows:
  A.block(0, nv, 6, 12) = -Jc.leftCols(6).transpose();             // M_u vdot + h_u = J_cu' lambda
  b.head(6) = -h.head(6);
  for (int i = 0; i < 4; ++i) {
    if (g.contact[i]) {                                            // stance: foot does not accelerate
      if (p_.w_contact <= 0.0) {                                   //   hard: an equality row
        A.block(6 + 3 * i, 0, 3, nv) = Jc.middleRows<3>(3 * i);
        b.segment<3>(6 + 3 * i) = -Jdv.segment<3>(3 * i);
      } else {                                                     //   soft: a heavy task, rows left empty
        addTask(Jc.middleRows<3>(3 * i), Jdv.segment<3>(3 * i), Vec3::Zero(), Vec3::Constant(p_.w_contact));
      }
    } else {                                                       // swing: no contact force
      A.block<3, 3>(6 + 3 * i, nv + 3 * i).setIdentity();
    }
  }

  // ---- inequalities l <= C y <= u ----
  Eigen::MatrixXd C = Eigen::MatrixXd::Zero(kIneq, kVars);
  Eigen::VectorXd l(kIneq), u(kIneq);
  for (int i = 0; i < 4; ++i) {
    C.block<5, 3>(5 * i, nv + 3 * i) << 1, 0, -p_.mu,
                                        -1, 0, -p_.mu,
                                        0, 1, -p_.mu,
                                        0, -1, -p_.mu,
                                        0, 0, 1;
    l.segment<4>(5 * i).setConstant(-1e20);
    u.segment<4>(5 * i).setZero();
    l(5 * i + 4) = 0.0;
    u(5 * i + 4) = p_.fz_max;
  }
  const Vec12 tau_max_pin = m.toPinOrder(p_.tau_max);
  C.block(20, 0, 12, nv) = M.bottomRows(12);                       // tau = M_a vdot + h_a - J_ca' lambda
  C.block(20, nv, 12, 12) = -Jc.rightCols(12).transpose();
  l.tail(12) = -tau_max_pin - h.tail(12);
  u.tail(12) = tau_max_pin - h.tail(12);

  if (!initialized_) {
    qp_.init(H, gv, A, b, C, l, u);
    initialized_ = true;
  } else {
    qp_.update(H, gv, A, b, C, l, u);
  }
  qp_.solve();

  WbcOutput out;
  out.status = static_cast<int>(qp_.results.info.status);
  out.ok = qp_.results.info.status == QPSolverOutput::PROXQP_SOLVED;
  if (!out.ok) {                     // keep the robot alive for a tick with the last good torque
    out.tau = last_tau_;
    return out;
  }
  const Eigen::VectorXd& y = qp_.results.x;
  const Eigen::VectorXd tau_pin =
      M.bottomRows(12) * y.head(nv) + h.tail(12) - Jc.rightCols(12).transpose() * y.tail(12);
  out.tau = m.toOurOrder(tau_pin);
  out.lambda = y.tail(12);
  last_tau_ = out.tau;
  return out;
}
}  // namespace loco
