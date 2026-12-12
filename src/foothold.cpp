#include "loco/foothold.hpp"
#include <cmath>
#include "loco/math.hpp"

namespace loco {
void FootholdPlanner::init(const RobotState& x, const RobotModel& m) {
  const Mat3 Rz = rotZ(eulerZYX(x.quat).z());
  double z = 0.0;
  for (int i = 0; i < kLegs; ++i) {
    const Vec3 f = m.footPos(i);
    nominal_[i] = Rz.transpose() * (f - x.p);
    nominal_[i].z() = 0.0;
    fh_.liftoff[i] = fh_.target[i] = f;
    z += f.z() / kLegs;
  }
  ground_z_ = z;
}

Vec3 FootholdPlanner::predictTouchdown(const RobotState& x, int leg, double t_ahead, const Vec3& v_des,
                                       double wz_des, double t_stance) const {
  const double yaw_td = eulerZYX(x.quat).z() + wz_des * t_ahead;
  Vec3 hip = x.p + v_des * t_ahead + rotZ(yaw_td) * nominal_[leg];   // nominal spot at touchdown
  hip.z() = ground_z_;
  Vec3 v = x.v; v.z() = 0.0;
  const double g = 9.81, z0 = p_.height;
  Vec3 step = 0.5 * t_stance * v                       // Raibert: land half a stance ahead
            + std::sqrt(z0 / g) * (v - v_des)          // capture-point feedback on velocity error
            + 0.5 * (z0 / g) * v.cross(Vec3(0, 0, wz_des));  // centripetal term when turning
  step.z() = 0.0;
  if (step.norm() > p_.max_reach) step *= p_.max_reach / step.norm();
  return hip + step;
}

Footholds FootholdPlanner::update(const RobotState& x, const Vec3& v_des, double wz_des, const GaitState& g,
                                  const RobotModel& m) {
  for (int i = 0; i < kLegs; ++i) {
    if (g.contact[i]) {
      fh_.liftoff[i] = m.footPos(i);                   // keep tracking the planted foot
      fh_.target[i] = fh_.liftoff[i];
    } else {
      if (was_contact_[i]) fh_.liftoff[i] = m.footPos(i);   // liftoff: freeze the start point
      fh_.target[i] = predictTouchdown(x, i, g.time_left[i], v_des, wz_des, g.t_stance);
    }
    was_contact_[i] = g.contact[i];
  }
  return fh_;
}

std::vector<std::array<Vec3, kLegs>> FootholdPlanner::horizonFeet(const RobotState& x, const Vec3& v_des,
                                                                  double wz_des, const GaitState& g,
                                                                  double dt_mpc) const {
  const int N = static_cast<int>(g.table.cols());
  std::vector<std::array<Vec3, kLegs>> out(N);
  for (int k = 0; k < N; ++k) {
    const double tk = k * dt_mpc;
    for (int i = 0; i < kLegs; ++i) {
      if (g.contact[i] && tk < g.time_left[i]) {
        out[k][i] = fh_.liftoff[i];                            // still on its current stance spot
      } else if (!g.contact[i] && tk < g.time_left[i] + g.t_stance) {
        out[k][i] = fh_.target[i];                             // the touchdown we are swinging to
      } else {                                                 // a later stance: predict it
        const double t_td = g.contact[i] ? g.time_left[i] + g.t_swing : g.time_left[i] + g.t_stance + g.t_swing;
        out[k][i] = predictTouchdown(x, i, t_td, v_des, wz_des, g.t_stance);
      }
    }
  }
  return out;
}
}  // namespace loco
