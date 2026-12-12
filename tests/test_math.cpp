#include <gtest/gtest.h>
#include "loco/math.hpp"
using namespace loco;

TEST(Math, SkewIsCrossProduct) {
  const Eigen::Vector3d a(1, 2, 3), b(-4, 0.5, 2);
  EXPECT_TRUE((skew(a) * b).isApprox(a.cross(b)));
}

TEST(Math, QuatExpMatchesAngleAxis) {
  const Eigen::Vector3d w(0.3, -0.2, 1.0);
  const double dt = 0.7;
  const Eigen::Quaterniond q = quatExp(0.5 * w * dt);
  const Eigen::Quaterniond ref(Eigen::AngleAxisd(w.norm() * dt, w.normalized()));
  EXPECT_TRUE(q.isApprox(ref, 1e-12));
}

TEST(Math, QuatErrorTakesTheShortWay) {
  const Eigen::Quaterniond q_ref(Eigen::AngleAxisd(350.0 * M_PI / 180.0, Eigen::Vector3d::UnitZ()));
  const Eigen::Vector3d e = quatError(q_ref, Eigen::Quaterniond::Identity());
  EXPECT_NEAR(e.z(), -10.0 * M_PI / 180.0, 1e-12);   // -10 deg, not +350
}

TEST(Math, EulerZYXRoundTrip) {
  const double roll = 0.1, pitch = -0.2, yaw = 2.5;
  const Eigen::Quaterniond q(Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) *
                             Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()) *
                             Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX()));
  EXPECT_TRUE(eulerZYX(q).isApprox(Eigen::Vector3d(roll, pitch, yaw), 1e-12));
}

TEST(Math, UnwrapYawIsContinuous) {
  EXPECT_NEAR(unwrapYaw(-3.1, 3.1), 2 * M_PI - 3.1, 1e-12);
}
