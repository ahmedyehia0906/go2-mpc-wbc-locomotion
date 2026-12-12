#include "loco/srbd_mpc.hpp"

#include <OsqpEigen/OsqpEigen.h>
#include <proxsuite/proxqp/dense/dense.hpp>
#include <algorithm>
#include <chrono>
#include <unsupported/Eigen/MatrixFunctions>   // .exp()
#include "loco/math.hpp"

namespace loco {
using Mat13 = Eigen::Matrix<double, 13, 13>;
using Mat13x12 = Eigen::Matrix<double, 13, 12>;

SrbdMpc::SrbdMpc(const MpcParams& p, double mass, const Mat3& I_body) : p_(p), mass_(mass), I_body_(I_body) {}

Vec13 srbdState(const RobotState& x, const Vec3& com, const Vec3& com_vel, double yaw_unwrapped) {
  const Vec3 rpy = eulerZYX(x.quat);
  Vec13 s;
  s << rpy.x(), rpy.y(), yaw_unwrapped, com, x.omega, com_vel, 9.81;
  return s;
}

void SrbdMpc::continuousModel(double yaw, const std::array<Vec3, 4>& r, Mat13& Ac, Mat13x12& Bc) const {
  const Mat3 Rz = rotZ(yaw);
  const Mat3 Iw_inv = (Rz * I_body_ * Rz.transpose()).inverse();   // world inertia, yaw only
  Ac.setZero();
  Bc.setZero();
  Ac.block<3, 3>(0, 6) = Rz.transpose();    // d(rpy)/dt ~ Rz' * omega   (small roll and pitch)
  Ac.block<3, 3>(3, 9) = Mat3::Identity();  // d(com)/dt = com velocity
  Ac(11, 12) = -1.0;                        // d(vz)/dt includes -g   (x[12] = g, constant)
  for (int i = 0; i < 4; ++i) {
    Bc.block<3, 3>(6, 3 * i) = Iw_inv * skew(r[i]);       // d(omega)/dt = I^-1 sum r_i x f_i
    Bc.block<3, 3>(9, 3 * i) = Mat3::Identity() / mass_;  // d(v)/dt = sum f_i / m - g
  }
}

void SrbdMpc::discretize(const Mat13& Ac, const Mat13x12& Bc, double dt, Mat13& Ad, Mat13x12& Bd) {
  Eigen::Matrix<double, 25, 25> M = Eigen::Matrix<double, 25, 25>::Zero();
  M.block<13, 13>(0, 0) = Ac * dt;
  M.block<13, 12>(0, 13) = Bc * dt;
  const Eigen::Matrix<double, 25, 25> E = M.exp();          // exact zero-order hold
  Ad = E.block<13, 13>(0, 0);
  Bd = E.block<13, 12>(0, 13);
}

bool SrbdMpc::solveOSQP(const Eigen::MatrixXd& H, Eigen::VectorXd& g, const Eigen::SparseMatrix<double>& Cs,
                        Eigen::VectorXd& lb, Eigen::VectorXd& ub, Eigen::VectorXd& U) {
  const int nu = static_cast<int>(H.rows()), nc = static_cast<int>(Cs.rows());
  // OSQP reads only the upper triangle of H
  std::vector<Eigen::Triplet<double>> ht;
  ht.reserve(nu * (nu + 1) / 2);
  for (int c = 0; c < nu; ++c)
    for (int r = 0; r <= c; ++r) ht.emplace_back(r, c, H(r, c));
  Eigen::SparseMatrix<double> Hs(nu, nu);
  Hs.setFromTriplets(ht.begin(), ht.end());
  Eigen::SparseMatrix<double> C = Cs;
  OsqpEigen::Solver solver;                                // a fresh solver each call: simple
  solver.settings()->setVerbosity(false);
  solver.settings()->setPolish(false);
  solver.settings()->setAbsoluteTolerance(1e-5);
  solver.settings()->setRelativeTolerance(1e-5);
  solver.settings()->setMaxIteration(4000);
  solver.data()->setNumberOfVariables(nu);
  solver.data()->setNumberOfConstraints(nc);
  if (!solver.data()->setHessianMatrix(Hs) || !solver.data()->setGradient(g) ||
      !solver.data()->setLinearConstraintsMatrix(C) || !solver.data()->setLowerBound(lb) ||
      !solver.data()->setUpperBound(ub) || !solver.initSolver())
    return false;
  const bool ran = solver.solveProblem() == OsqpEigen::ErrorExitFlag::NoError;
  const auto st = solver.getStatus();
  if (!ran || (st != OsqpEigen::Status::Solved && st != OsqpEigen::Status::SolvedInaccurate)) return false;
  U = solver.getSolution();
  return true;
}

bool SrbdMpc::solveProxQP(const Eigen::MatrixXd& H, const Eigen::VectorXd& g, const Eigen::SparseMatrix<double>& Cs,
                          const Eigen::VectorXd& lb, const Eigen::VectorXd& ub, Eigen::VectorXd& U) {
  using namespace proxsuite::proxqp;
  const int nu = static_cast<int>(H.rows()), nc = static_cast<int>(Cs.rows());
  if (!prox_ || prox_->model.dim != nu || prox_->model.n_in != nc) {
    prox_ = std::make_unique<dense::QP<double>>(nu, 0, nc);
    prox_->settings.eps_abs = 1e-6;
    prox_->settings.eps_primal_inf = 1e-9;
    prox_->settings.eps_dual_inf = 1e-9;
    prox_->settings.verbose = false;
    prox_->settings.initial_guess = InitialGuessStatus::WARM_START_WITH_PREVIOUS_RESULT;
    prox_->init(H, g, std::nullopt, std::nullopt, Eigen::MatrixXd(Cs), lb, ub);
  } else {
    prox_->update(H, g, std::nullopt, std::nullopt, Eigen::MatrixXd(Cs), lb, ub);
  }
  prox_->solve();
  if (prox_->results.info.status != QPSolverOutput::PROXQP_SOLVED) {
    // Rarely (about 1 solve in 1700 here) the warm start from the previous plan makes ProxQP
    // declare this always-feasible QP primal infeasible with a primal residual of 1e-9.
    // Retry once from a cold start before giving up.
    prox_->settings.initial_guess = InitialGuessStatus::NO_INITIAL_GUESS;
    prox_->init(H, g, std::nullopt, std::nullopt, Eigen::MatrixXd(Cs), lb, ub);
    prox_->solve();
    prox_->settings.initial_guess = InitialGuessStatus::WARM_START_WITH_PREVIOUS_RESULT;
  }
  if (prox_->results.info.status != QPSolverOutput::PROXQP_SOLVED) return false;
  U = prox_->results.x;
  return true;
}

MpcOutput SrbdMpc::solve(const Vec13& x0, const Eigen::MatrixXd& X, const Eigen::Matrix<int, 4, Eigen::Dynamic>& table,
                         const std::vector<std::array<Vec3, 4>>& feet) {
  const auto t0 = std::chrono::steady_clock::now();
  const int N = p_.N, nu = 12 * N, nx = 13 * N;

  // 1. Discrete model per step (yaw and lever arms change along the horizon)
  std::vector<Mat13> Ad(N);
  std::vector<Mat13x12> Bd(N);
  for (int k = 0; k < N; ++k) {
    // Lever arms: foot relative to where the CoM will be. Predict it from the CURRENT CoM moving at
    // the reference velocity, not from the reference CoM: that can be up to max_pos_err away, and a
    // 10 cm error in r_i is a large error in the predicted body torques.
    std::array<Vec3, 4> r;
    Vec3 com_k = x0.segment<3>(3) + (k + 1) * p_.dt * X.col(k).segment<3>(9);
    com_k.z() = X(5, k);
    for (int i = 0; i < 4; ++i) r[i] = feet[k][i] - com_k;
    Mat13 Ac; Mat13x12 Bc;
    continuousModel(X(2, k), r, Ac, Bc);
    discretize(Ac, Bc, p_.dt, Ad[k], Bd[k]);
  }

  // 2. Condense: X = Aqp x0 + Bqp U, built recursively
  Eigen::MatrixXd Aqp(nx, 13), Bqp = Eigen::MatrixXd::Zero(nx, nu);
  Aqp.block<13, 13>(0, 0) = Ad[0];
  Bqp.block<13, 12>(0, 0) = Bd[0];
  for (int k = 1; k < N; ++k) {
    Aqp.block<13, 13>(13 * k, 0) = Ad[k] * Aqp.block<13, 13>(13 * (k - 1), 0);
    for (int j = 0; j < k; ++j)
      Bqp.block<13, 12>(13 * k, 12 * j) = Ad[k] * Bqp.block<13, 12>(13 * (k - 1), 12 * j);
    Bqp.block<13, 12>(13 * k, 12 * k) = Bd[k];
  }

  // 3. Cost: sum ||x_k - xref_k||_Q^2 + alpha ||U - U_nom||^2  ->  0.5 U'HU + g'U
  //    U_nom = weight shared by the stance feet. Regularising toward zero instead would bias
  //    the first force upward (late forces get squeezed to zero, early ones compensate).
  Eigen::VectorXd Xref(nx), L(nx);
  for (int k = 0; k < N; ++k) {
    Xref.segment<13>(13 * k) = X.col(k);
    L.segment<13>(13 * k) = p_.Q;
  }
  const Eigen::MatrixXd BtL = Bqp.transpose() * L.asDiagonal();
  Eigen::MatrixXd H = 2.0 * BtL * Bqp;
  H.diagonal().array() += 2.0 * p_.alpha;
  Eigen::VectorXd U_nom = Eigen::VectorXd::Zero(nu);
  for (int k = 0; k < N; ++k) {
    const int n = table.col(k).sum();
    for (int i = 0; i < 4; ++i)
      if (table(i, k) && n > 0) U_nom[12 * k + 3 * i + 2] = mass_ * X(12, k) / n;
  }
  Eigen::VectorXd g = 2.0 * BtL * (Aqp * x0 - Xref) - 2.0 * p_.alpha * U_nom;
  // Forces enter through dt/m ~ 1e-3, so H is ~1e-4: rescale the cost (same minimiser) so that
  // OSQP's absolute tolerances mean something. Without this the first force is off by ~5 %.
  const double scale = 1.0 / std::max(1e-12, H.diagonal().maxCoeff());
  H *= scale;
  g *= scale;

  // 4. Constraints per foot per step: 4 friction-pyramid rows + 0 <= fz <= c*fmax
  const int nc = 5 * 4 * N;
  std::vector<Eigen::Triplet<double>> ct;
  Eigen::VectorXd lb(nc), ub(nc);
  for (int k = 0, row = 0; k < N; ++k) {
    for (int i = 0; i < 4; ++i, row += 5) {
      const int c = 12 * k + 3 * i;
      const double mu = p_.mu;
      ct.emplace_back(row, c, 1); ct.emplace_back(row, c + 2, -mu);
      ct.emplace_back(row + 1, c, -1); ct.emplace_back(row + 1, c + 2, -mu);
      ct.emplace_back(row + 2, c + 1, 1); ct.emplace_back(row + 2, c + 2, -mu);
      ct.emplace_back(row + 3, c + 1, -1); ct.emplace_back(row + 3, c + 2, -mu);
      ct.emplace_back(row + 4, c + 2, 1);
      lb.segment<4>(row).setConstant(-OsqpEigen::INFTY);
      ub.segment<4>(row).setZero();
      lb(row + 4) = 0.0;
      ub(row + 4) = table(i, k) ? p_.fz_max : 0.0;   // swing foot -> no force
    }
  }
  Eigen::SparseMatrix<double> Cs(nc, nu);
  Cs.setFromTriplets(ct.begin(), ct.end());

  MpcOutput out;
  Eigen::VectorXd U;
  if (p_.solver == "proxqp") {
    out.ok = solveProxQP(H, g, Cs, lb, ub, U);
  } else {
    out.ok = solveOSQP(H, g, Cs, lb, ub, U);
  }
  if (out.ok) {
    out.f = U.head<12>();                                   // apply only the first step
    const Eigen::VectorXd Xp = Aqp * x0 + Bqp * U;
    Xpred_ = Eigen::Map<const Eigen::MatrixXd>(Xp.data(), 13, N);
  }
  out.solve_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  return out;
}
}  // namespace loco
