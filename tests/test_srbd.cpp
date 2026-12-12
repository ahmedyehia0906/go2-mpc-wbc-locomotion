#include <gtest/gtest.h>
#include "loco/srbd_mpc.hpp"
using namespace loco;

namespace {
const double kMass = 15.2;
Mat3 inertia() { return Eigen::Vector3d(0.07, 0.26, 0.24).asDiagonal(); }
std::array<Vec3, 4> standingFeet() {         // feet around a CoM at (0, 0, 0.26)
  return {Vec3(0.19, 0.14, 0.0), Vec3(0.19, -0.14, 0.0), Vec3(-0.19, 0.14, 0.0), Vec3(-0.19, -0.14, 0.0)};
}
Vec13 hover() { Vec13 x; x << 0, 0, 0, 0, 0, 0.26, 0, 0, 0, 0, 0, 0, 9.81; return x; }
}  // namespace

TEST(Srbd, DiscretisationMatchesEulerForSmallDt) {
  SrbdMpc mpc(MpcParams{}, kMass, inertia());
  std::array<Vec3, 4> r;
  for (int i = 0; i < 4; ++i) r[i] = standingFeet()[i] - Vec3(0, 0, 0.26);
  Eigen::Matrix<double, 13, 13> Ac, Ad;
  Eigen::Matrix<double, 13, 12> Bc, Bd;
  mpc.continuousModel(0.3, r, Ac, Bc);
  SrbdMpc::discretize(Ac, Bc, 1e-4, Ad, Bd);
  EXPECT_LT((Ad - (Eigen::Matrix<double, 13, 13>::Identity() + Ac * 1e-4)).norm(), 1e-6);
  EXPECT_LT((Bd - Bc * 1e-4).norm(), 1e-6);
}

TEST(Srbd, FreeFallWithoutForces) {
  // No force: the CoM must fall with g. One 0.1 s step from rest gives dz = -0.5 g dt^2.
  SrbdMpc mpc(MpcParams{}, kMass, inertia());
  std::array<Vec3, 4> r{};
  Eigen::Matrix<double, 13, 13> Ac, Ad;
  Eigen::Matrix<double, 13, 12> Bc, Bd;
  mpc.continuousModel(0.0, r, Ac, Bc);
  SrbdMpc::discretize(Ac, Bc, 0.1, Ad, Bd);
  const Vec13 x1 = Ad * hover();
  EXPECT_NEAR(x1[5], 0.26 - 0.5 * 9.81 * 0.01, 1e-12);
  EXPECT_NEAR(x1[11], -0.981, 1e-12);
}

TEST(Srbd, HoverNeedsWeightSplitOverFeet) {
  MpcParams p;
  SrbdMpc mpc(p, kMass, inertia());
  Eigen::MatrixXd X(13, p.N);
  for (int k = 0; k < p.N; ++k) X.col(k) = hover();
  Eigen::Matrix<int, 4, Eigen::Dynamic> table = Eigen::Matrix<int, 4, Eigen::Dynamic>::Ones(4, p.N);
  std::vector<std::array<Vec3, 4>> feet(p.N, standingFeet());
  const MpcOutput out = mpc.solve(hover(), X, table, feet);
  ASSERT_TRUE(out.ok);
  double fz = 0.0;
  for (int i = 0; i < 4; ++i) fz += out.f[3 * i + 2];
  EXPECT_NEAR(fz, kMass * 9.81, 1.0);
  for (int i = 0; i < 4; ++i) EXPECT_NEAR(out.f[3 * i + 2], kMass * 9.81 / 4, 2.0);
}

TEST(Srbd, SwingFeetGetNoForce) {
  MpcParams p;
  SrbdMpc mpc(p, kMass, inertia());
  Eigen::MatrixXd X(13, p.N);
  for (int k = 0; k < p.N; ++k) X.col(k) = hover();
  Eigen::Matrix<int, 4, Eigen::Dynamic> table(4, p.N);
  table.row(0).setOnes(); table.row(3).setOnes();      // trot: FL + RR in stance
  table.row(1).setZero(); table.row(2).setZero();
  std::vector<std::array<Vec3, 4>> feet(p.N, standingFeet());
  const MpcOutput out = mpc.solve(hover(), X, table, feet);
  ASSERT_TRUE(out.ok);
  EXPECT_LT(out.f.segment<3>(3).norm(), 1e-3);
  EXPECT_LT(out.f.segment<3>(6).norm(), 1e-3);
  EXPECT_NEAR(out.f[2] + out.f[11], kMass * 9.81, 2.0);
  for (int i : {0, 3}) {                                // friction pyramid respected
    EXPECT_LE(std::abs(out.f[3 * i]), p.mu * out.f[3 * i + 2] + 1e-3);
    EXPECT_LE(std::abs(out.f[3 * i + 1]), p.mu * out.f[3 * i + 2] + 1e-3);
  }
}
