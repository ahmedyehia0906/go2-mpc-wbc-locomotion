#include "loco/sim_bridge.hpp"
#include "loco/math.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace loco {
namespace {
const char* kLeg[4] = {"FL", "FR", "RL", "RR"};
const char* kPart[3] = {"hip", "thigh", "calf"};

int idOrThrow(const mjModel* m, mjtObj type, const std::string& name) {
  const int id = mj_name2id(m, type, name.c_str());
  if (id < 0) throw std::runtime_error("SimBridge: '" + name + "' not found in the MuJoCo model");
  return id;
}
}  // namespace

SimBridge::SimBridge(const mjModel* m) {
  for (int l = 0; l < 4; ++l) {
    for (int k = 0; k < 3; ++k) {
      const int i = 3 * l + k;
      const std::string base = std::string(kLeg[l]) + "_" + kPart[k];
      const int jid = idOrThrow(m, mjOBJ_JOINT, base + "_joint");
      qadr_[i] = m->jnt_qposadr[jid];
      vadr_[i] = m->jnt_dofadr[jid];
      act_[i] = idOrThrow(m, mjOBJ_ACTUATOR, base);
    }
  }
  gyro_adr_ = m->sensor_adr[idOrThrow(m, mjOBJ_SENSOR, "imu_gyro")];
  acc_adr_ = m->sensor_adr[idOrThrow(m, mjOBJ_SENSOR, "imu_acc")];
  base_body_ = idOrThrow(m, mjOBJ_BODY, "base");
}

RobotState SimBridge::truth(const mjModel* /*m*/, const mjData* d) const {
  RobotState s;
  s.t = d->time;
  s.p = Vec3(d->qpos[0], d->qpos[1], d->qpos[2]);
  s.quat = Eigen::Quaterniond(d->qpos[3], d->qpos[4], d->qpos[5], d->qpos[6]);  // w,x,y,z
  s.quat.normalize();
  s.v = Vec3(d->qvel[0], d->qvel[1], d->qvel[2]);                  // free joint: world frame
  s.omega = s.R() * Vec3(d->qvel[3], d->qvel[4], d->qvel[5]);      // free joint: body frame
  for (int i = 0; i < 12; ++i) {
    s.q[i] = d->qpos[qadr_[i]];
    s.dq[i] = d->qvel[vadr_[i]];
  }
  s.gyro_b = Vec3(d->sensordata[gyro_adr_], d->sensordata[gyro_adr_ + 1], d->sensordata[gyro_adr_ + 2]);
  s.acc_b = Vec3(d->sensordata[acc_adr_], d->sensordata[acc_adr_ + 1], d->sensordata[acc_adr_ + 2]);
  return s;
}

RobotState SimBridge::read(const mjModel* m, const mjData* d) {
  RobotState s = truth(m, d);
  s.p.setZero();                                             // not measurable
  s.v.setZero();
  s.quat = (s.quat * quatExp(0.5 * noise_.orientation * randn3())).normalized();
  s.gyro_b += noise_.gyro * randn3();
  s.omega = s.R() * s.gyro_b;                                // the controller sees the noisy gyro
  s.acc_b += noise_.acc * randn3() + noise_.acc_bias;
  for (int i = 0; i < 12; ++i) {
    s.q[i] += noise_.q * gauss_(rng_);
    s.dq[i] += noise_.dq * gauss_(rng_);
  }
  return s;
}

void SimBridge::write(const mjModel* m, mjData* d, const Vec12& tau) const {
  for (int i = 0; i < 12; ++i) {
    const int a = act_[i];
    const double lo = m->actuator_ctrlrange[2 * a], hi = m->actuator_ctrlrange[2 * a + 1];
    d->ctrl[a] = std::clamp(tau[i], lo, hi);  // later: tau -> QDD actuator model -> ctrl
  }
}

void SimBridge::push(const mjModel* /*m*/, mjData* d, const Vec3& f_world) const {
  for (int k = 0; k < 3; ++k) d->xfrc_applied[6 * base_body_ + k] = f_world[k];
}

Vec12 SimBridge::pdTorque(const RobotState& s, const Vec12& q_des, double kp, double kd) const {
  return kp * (q_des - s.q) - kd * s.dq;
}
Vec12 SimBridge::torqueLimits(const mjModel* m) const {
  Vec12 lim;
  for (int i = 0; i < 12; ++i) lim[i] = m->actuator_ctrlrange[2 * act_[i] + 1];
  return lim;
}
Vec12 SimBridge::frictionCompensation(const mjModel* m, const RobotState& s) const {
  Vec12 tau;
  for (int i = 0; i < 12; ++i) {
    const double b = m->dof_damping[vadr_[i]], fc = m->dof_frictionloss[vadr_[i]];
    tau[i] = b * s.dq[i] + fc * std::tanh(s.dq[i] / 0.05);   // smooth sign() near zero speed
  }
  return tau;
}
}  // namespace loco
