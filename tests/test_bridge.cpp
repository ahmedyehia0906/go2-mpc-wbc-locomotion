#include <gtest/gtest.h>
#include <mujoco/mujoco.h>
#include "loco/sim_bridge.hpp"
using namespace loco;

class BridgeTest : public ::testing::Test {
 protected:
  void SetUp() override {
    char err[1000] = "";
    m = mj_loadXML(LOCO_MODEL_DIR "/scene.xml", nullptr, err, sizeof(err));
    ASSERT_NE(m, nullptr) << err;
    d = mj_makeData(m);
  }
  void TearDown() override { mj_deleteData(d); mj_deleteModel(m); }
  mjModel* m = nullptr;
  mjData* d = nullptr;
};

TEST_F(BridgeTest, AllNamesResolve) { EXPECT_NO_THROW(SimBridge bridge(m)); }

TEST_F(BridgeTest, FramesAfterNinetyDegreeYaw) {
  SimBridge bridge(m);
  const double c = std::cos(M_PI / 4), s = std::sin(M_PI / 4);      // 90 deg about z
  d->qpos[3] = c; d->qpos[4] = 0; d->qpos[5] = 0; d->qpos[6] = s;    // w,x,y,z
  d->qvel[0] = 1.0; d->qvel[1] = 0; d->qvel[2] = 0;                  // world x
  d->qvel[3] = 1.0; d->qvel[4] = 0; d->qvel[5] = 0;                  // body x roll rate
  mj_forward(m, d);
  const RobotState st = bridge.truth(m, d);
  EXPECT_TRUE(st.v.isApprox(Vec3(1, 0, 0)));                 // linear stays in world axes
  EXPECT_TRUE(st.omega.isApprox(Vec3(0, 1, 0), 1e-12));      // body x is world y after the yaw
  EXPECT_NEAR(st.quat.w(), c, 1e-12);
  EXPECT_NEAR(st.quat.z(), s, 1e-12);
}

TEST_F(BridgeTest, AccelerometerReadsZeroInFreeFall) {
  SimBridge bridge(m);
  mj_resetDataKeyframe(m, d, 0); // joints inside their limits (qpos0 has the calf out of range)
  mju_zero(d->ctrl, m->nu);       // the keyframe's ctrl holds angles, which a <motor> reads as N*m
  d->qpos[2] = 2.0;               // high in the air: no contact, only gravity acts
  mj_forward(m, d);
  const RobotState st = bridge.truth(m, d);
  EXPECT_LT(st.acc_b.norm(), 1e-6);   // specific force = a - g = 0 in free fall
}
