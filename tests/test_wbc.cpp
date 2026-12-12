#include <gtest/gtest.h>
#include <mujoco/mujoco.h>
#include "loco/robot_model.hpp"
#include "loco/sim_bridge.hpp"
#include "loco/wbc.hpp"
using namespace loco;

TEST(Wbc, StaticBalanceAtHomePose) {
  char err[1000] = "";
  mjModel* m = mj_loadXML(LOCO_MODEL_DIR "/scene.xml", nullptr, err, sizeof(err));
  ASSERT_NE(m, nullptr) << err;
  mjData* d = mj_makeData(m);
  mj_resetDataKeyframe(m, d, 0);
  mj_forward(m, d);
  SimBridge bridge(m);
  RobotModel model(LOCO_MODEL_DIR "/go2.xml");
  const RobotState x = bridge.truth(m, d);
  model.update(x);

  WbcParams p; p.tau_max = bridge.torqueLimits(m);
  WholeBodyQP wbc(p);
  GaitState g; SwingRef sw; MpcOutput f;
  for (int i = 0; i < 4; ++i) f.f[3 * i + 2] = model.mass() * 9.81 / 4.0;
  BaseRef ref; ref.p = x.p; ref.R = x.R();
  const WbcOutput u = wbc.solve(model, g, f, ref, sw, x);

  ASSERT_TRUE(u.ok) << "status " << u.status;
  double fz = 0.0;
  for (int i = 0; i < 4; ++i) fz += u.lambda[3 * i + 2];
  EXPECT_NEAR(fz, model.mass() * 9.81, 1.0);                     // forces carry the weight
  for (int i = 0; i < 4; ++i) {                                   // inside the friction cone
    const Vec3 li = u.lambda.segment<3>(3 * i);
    EXPECT_LE(std::abs(li.x()), p.mu * li.z() + 1e-6);
    EXPECT_LE(std::abs(li.y()), p.mu * li.z() + 1e-6);
  }
  EXPECT_TRUE((u.tau.cwiseAbs().array() <= p.tau_max.array() + 1e-6).all());
  mj_deleteData(d);
  mj_deleteModel(m);
}

TEST(Wbc, SwingLegCarriesNoForce) {
  char err[1000] = "";
  mjModel* m = mj_loadXML(LOCO_MODEL_DIR "/scene.xml", nullptr, err, sizeof(err));
  ASSERT_NE(m, nullptr) << err;
  mjData* d = mj_makeData(m);
  mj_resetDataKeyframe(m, d, 0);
  mj_forward(m, d);
  SimBridge bridge(m);
  RobotModel model(LOCO_MODEL_DIR "/go2.xml");
  const RobotState x = bridge.truth(m, d);
  model.update(x);
  WbcParams p; p.tau_max = bridge.torqueLimits(m);
  WholeBodyQP wbc(p);
  GaitState g; g.contact = {true, false, false, true};            // trot: FR and RL swing
  SwingRef sw;
  for (int i = 0; i < 4; ++i) sw.p[i] = model.footPos(i);
  MpcOutput f;
  f.f[2] = f.f[11] = model.mass() * 9.81 / 2.0;
  BaseRef ref; ref.p = x.p; ref.R = x.R();
  const WbcOutput u = wbc.solve(model, g, f, ref, sw, x);
  ASSERT_TRUE(u.ok) << "status " << u.status;
  EXPECT_LT(u.lambda.segment<3>(3).norm(), 1e-6);
  EXPECT_LT(u.lambda.segment<3>(6).norm(), 1e-6);
  mj_deleteData(d);
  mj_deleteModel(m);
}
