#pragma once
// Turns a velocity command into the base reference for the WBC (now) and the MPC (horizon).
#include "loco/robot_model.hpp"
#include "loco/types.hpp"

namespace loco {
struct RefParams {
  double height = 0.27;          // m, base height to hold
  double ramp_lin = 1.0;         // m/s^2, max change rate of the commanded linear velocity
  double ramp_ang = 2.0;         // rad/s^2
  double max_pos_err = 0.10;     // m, the xy reference stays this close to the robot
  double max_yaw_err = 0.30;     // rad
};

class ReferenceGen {
 public:
  explicit ReferenceGen(const RefParams& p = {}) : prm_(p) {}
  void init(const RobotState& x);                       // start from where the robot is
  // Advance by dt toward the target command; returns the reference for "now".
  BaseRef update(const RobotState& x, const Command& target, double dt);
  // 13 x N reference for the MPC: (roll, pitch, yaw, com, omega, com velocity, g)
  Eigen::MatrixXd horizon(const RobotState& x, const RobotModel& m, int N, double dt_mpc) const;
  const Command& command() const { return cmd_; }       // the ramped command actually used
  Vec3 velocityWorld() const;
  double yawRef() const { return yaw_; }
  void setHeight(double h) { prm_.height = h; }

 private:
  RefParams prm_;
  Command cmd_;
  Vec3 pos_ = Vec3::Zero();        // xy reference (z unused)
  double yaw_ = 0.0, yaw_prev_meas_ = 0.0, yaw_meas_unwrapped_ = 0.0;
};
}  // namespace loco
