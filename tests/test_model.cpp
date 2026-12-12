#include <gtest/gtest.h>
#include <mujoco/mujoco.h>
#include <random>
#include "loco/robot_model.hpp"
#include "loco/sim_bridge.hpp"
using namespace loco;

class ModelTest : public ::testing::Test {
 protected:
  void SetUp() override {
    char err[1000] = "";
    m = mj_loadXML(LOCO_MODEL_DIR "/scene.xml", nullptr, err, sizeof(err));
    ASSERT_NE(m, nullptr) << err;
    d = mj_makeData(m);
  }
  void TearDown() override { mj_deleteData(d); mj_deleteModel(m); }
  // Random pose: base anywhere, random orientation, joints within +-0.5 rad of home.
  void randomize(std::mt19937& rng, bool identity_base = false) {
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    mj_resetDataKeyframe(m, d, 0);
    d->qpos[0] = u(rng); d->qpos[1] = u(rng); d->qpos[2] = 1.0 + 0.2 * u(rng);
    Eigen::Quaterniond q = identity_base ? Eigen::Quaterniond::Identity()
                                         : Eigen::Quaterniond(Eigen::Vector4d::Random()).normalized();
    d->qpos[3] = q.w(); d->qpos[4] = q.x(); d->qpos[5] = q.y(); d->qpos[6] = q.z();
    for (int i = 7; i < m->nq; ++i) d->qpos[i] += 0.5 * u(rng);
    for (int i = 0; i < m->nv; ++i) d->qvel[i] = u(rng);
    mj_forward(m, d);
  }
  mjModel* m = nullptr;
  mjData* d = nullptr;
};

TEST_F(ModelTest, MassMatchesMuJoCo) {
  RobotModel rm(LOCO_MODEL_DIR "/go2.xml");
  double mj_mass = 0.0;
  for (int b = 0; b < m->nbody; ++b) mj_mass += m->body_mass[b];
  EXPECT_NEAR(rm.mass(), mj_mass, 1e-6);
}

TEST_F(ModelTest, CoMAndFeetMatchMuJoCo) {
  RobotModel rm(LOCO_MODEL_DIR "/go2.xml");
  SimBridge bridge(m);
  std::mt19937 rng(0);
  const char* foot_geom[4] = {"FL", "FR", "RL", "RR"};
  for (int trial = 0; trial < 20; ++trial) {
    randomize(rng);
    rm.update(bridge.truth(m, d));
    const int root = mj_name2id(m, mjOBJ_BODY, "base");
    EXPECT_LT((rm.com() - Vec3(d->subtree_com[3 * root], d->subtree_com[3 * root + 1],
                               d->subtree_com[3 * root + 2])).norm(), 1e-6);
    for (int l = 0; l < 4; ++l) {
      const int g = mj_name2id(m, mjOBJ_GEOM, foot_geom[l]);
      const Vec3 mj_foot(d->geom_xpos[3 * g], d->geom_xpos[3 * g + 1], d->geom_xpos[3 * g + 2]);
      EXPECT_LT((rm.footPos(l) - mj_foot).norm(), 1e-6) << "leg " << l;
    }
  }
}

TEST_F(ModelTest, FootVelocityMatchesMuJoCo) {
  // J v from Pinocchio vs MuJoCo's own velocity of the foot geom: tests every frame convention.
  RobotModel rm(LOCO_MODEL_DIR "/go2.xml");
  SimBridge bridge(m);
  std::mt19937 rng(1);
  const char* foot_geom[4] = {"FL", "FR", "RL", "RR"};
  for (int trial = 0; trial < 20; ++trial) {
    randomize(rng);
    const RobotState s = bridge.truth(m, d);
    rm.update(s);
    for (int l = 0; l < 4; ++l) {
      mjtNum res[6];
      mj_objectVelocity(m, d, mjOBJ_GEOM, mj_name2id(m, mjOBJ_GEOM, foot_geom[l]), res, 0);  // [ang; lin], world
      const Vec3 mj_v(res[3], res[4], res[5]);
      const Vec3 pin_v = rm.footJacobian(l) * rm.vPin();
      EXPECT_LT((pin_v - mj_v).norm(), 1e-6) << "leg " << l;
      EXPECT_LT((rm.footVel(l) - mj_v).norm(), 1e-6) << "leg " << l;
    }
  }
}

TEST_F(ModelTest, MassMatrixAndGravityMatchMuJoCo) {
  // With the base at identity orientation, MuJoCo's and Pinocchio's base velocity
  // coordinates coincide, so M and the gravity vector must match entry by entry
  // (joint order is the same in both: the XML order).
  RobotModel rm(LOCO_MODEL_DIR "/go2.xml");
  SimBridge bridge(m);
  std::mt19937 rng(2);
  randomize(rng, /*identity_base=*/true);
  for (int i = 0; i < m->nv; ++i) d->qvel[i] = 0.0;   // v = 0: bias force is gravity only
  mj_forward(m, d);
  rm.update(bridge.truth(m, d));
  Eigen::MatrixXd M_mj(m->nv, m->nv);
  mj_fullM(m, d, M_mj.data());                          // dense copy; M is symmetric
  EXPECT_LT((rm.M() - M_mj).cwiseAbs().maxCoeff(), 1e-6);
  const Eigen::Map<const Eigen::VectorXd> g_mj(d->qfrc_bias, m->nv);
  EXPECT_LT((rm.h() - g_mj).cwiseAbs().maxCoeff(), 1e-6);
}
