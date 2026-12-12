#pragma once
// Where each swinging foot should land (Raibert heuristic + capture-point feedback),
// plus the foot positions the MPC needs over its horizon.
#include <vector>
#include "loco/robot_model.hpp"
#include "loco/types.hpp"

namespace loco {
struct FootholdParams {
  double max_reach = 0.15;   // m, max horizontal distance of a target from its nominal spot
  double height = 0.27;      // m, nominal base height (sets the capture-point gain sqrt(z/g))
};

class FootholdPlanner {
 public:
  explicit FootholdPlanner(const FootholdParams& p = {}) : p_(p) {}
  // Call once while all feet are on the ground: records each foot's nominal offset from the base.
  void init(const RobotState& x, const RobotModel& m);
  Footholds update(const RobotState& x, const Vec3& v_des_world, double wz_des, const GaitState& g,
                   const RobotModel& m);
  // Foot positions over the MPC horizon (world), one array per step.
  std::vector<std::array<Vec3, kLegs>> horizonFeet(const RobotState& x, const Vec3& v_des_world, double wz_des,
                                                   const GaitState& g, double dt_mpc) const;
  const Footholds& footholds() const { return fh_; }

 private:
  Vec3 predictTouchdown(const RobotState& x, int leg, double t_ahead, const Vec3& v_des, double wz_des,
                        double t_stance) const;
  FootholdParams p_;
  std::array<Vec3, kLegs> nominal_{};   // foot offset from the base, heading frame (x, y)
  std::array<bool, kLegs> was_contact_{{true, true, true, true}};
  double ground_z_ = 0.022;             // foot-centre height when standing
  Footholds fh_;
};
}  // namespace loco
