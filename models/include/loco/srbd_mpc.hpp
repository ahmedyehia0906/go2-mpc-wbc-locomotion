#pragma once
// Convex model-predictive control on the single-rigid-body model (Di Carlo et al., 2018).
// State x = (roll, pitch, yaw, com, omega_world, com_velocity, g) in R^13; input = 4 ground forces.
#include <Eigen/Sparse>
#include <array>
#include <memory>
#include <string>
#include <vector>
#include <proxsuite/proxqp/dense/dense.hpp>
#include "loco/types.hpp"

namespace loco {
using Vec13 = Eigen::Matrix<double, 13, 1>;

struct MpcParams {
  int N = 10;                    // horizon steps
  double dt = 0.03;              // s per step
  double mu = 0.6;               // friction coefficient
  double fz_max = 150.0;         // N per foot
  double alpha = 1e-5;           // weight pulling forces toward an even split of the weight
  std::string solver = "osqp";   // osqp | proxqp (both solve the same QP)
  Vec13 Q = (Vec13() << 0.25, 0.25, 10, 2, 2, 50, 0, 0, 0.3, 0.2, 0.2, 0.1, 0).finished();
};

class SrbdMpc {
 public:
  SrbdMpc(const MpcParams& p, double mass, const Mat3& I_body);
  // x0: current state; X: 13 x N reference (column k = target at step k+1);
  // table: 4 x N planned contact; feet[k][i]: foot positions (world) at step k.
  MpcOutput solve(const Vec13& x0, const Eigen::MatrixXd& X, const Eigen::Matrix<int, 4, Eigen::Dynamic>& table,
                  const std::vector<std::array<Vec3, 4>>& feet);
  const Eigen::MatrixXd& predicted() const { return Xpred_; }   // 13 x N
  const MpcParams& params() const { return p_; }

  // Exposed for unit tests.
  void continuousModel(double yaw, const std::array<Vec3, 4>& r, Eigen::Matrix<double, 13, 13>& Ac,
                       Eigen::Matrix<double, 13, 12>& Bc) const;
  static void discretize(const Eigen::Matrix<double, 13, 13>& Ac, const Eigen::Matrix<double, 13, 12>& Bc, double dt,
                         Eigen::Matrix<double, 13, 13>& Ad, Eigen::Matrix<double, 13, 12>& Bd);

 private:
  bool solveOSQP(const Eigen::MatrixXd& H, Eigen::VectorXd& g, const Eigen::SparseMatrix<double>& C,
                 Eigen::VectorXd& lb, Eigen::VectorXd& ub, Eigen::VectorXd& U);
  bool solveProxQP(const Eigen::MatrixXd& H, const Eigen::VectorXd& g, const Eigen::SparseMatrix<double>& C,
                   const Eigen::VectorXd& lb, const Eigen::VectorXd& ub, Eigen::VectorXd& U);
  MpcParams p_;
  double mass_;
  Mat3 I_body_;
  Eigen::MatrixXd Xpred_;
  std::unique_ptr<proxsuite::proxqp::dense::QP<double>> prox_;   // kept alive for warm starts
};

// Build the MPC state from the robot state: ZYX angles (yaw unwrapped by the caller), CoM, world omega.
Vec13 srbdState(const RobotState& x, const Vec3& com, const Vec3& com_vel, double yaw_unwrapped);
}  // namespace loco
