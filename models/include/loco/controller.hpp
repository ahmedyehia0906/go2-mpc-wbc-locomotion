#pragma once
// Quadruped locomotion controller pipeline:
//   gait scheduler -> reference generator -> Raibert footholds -> swing trajectories -> SRBD MPC -> WBC QP.
#include <memory>
#include "loco/foothold.hpp"
#include "loco/gait.hpp"
#include "loco/reference.hpp"
#include "loco/robot_model.hpp"
#include "loco/srbd_mpc.hpp"
#include "loco/swing.hpp"
#include "loco/wbc.hpp"

namespace loco {
struct ControllerParams {
  WbcParams wbc;
  RefParams ref;
  FootholdParams foothold;
  MpcParams mpc;
  double swing_height = 0.08;   // m, foot apex clearance
  bool use_mpc = true;          // false: static weight split m*g/n_stance (ablation baseline)
  double mpc_rate_hz = 100.0;   // MPC re-planning rate
};

class Controller {
 public:
  Controller(RobotModel& model, const ControllerParams& p);
  void start(const RobotState& x);                         // hand-over from startup standing PD
  void setGait(const GaitParams& g, double t) { gait_.set(g, t); }
  WbcOutput step(const RobotState& x, const Command& cmd, double dt);

  // Read-only state for logging and diagnostics
  const GaitState& gait() const { return gs_; }
  const BaseRef& reference() const { return ref_; }
  const Footholds& footholds() const { return foot_.footholds(); }
  const SwingRef& swing() const { return sw_; }
  const MpcOutput& forces() const { return f_; }
  const ReferenceGen& refgen() const { return refgen_; }
  double lastMpcUs() const { return mpc_us_; }
  int mpcFails() const { return mpc_fails_; }
  int mpcSolves() const { return mpc_solves_; }

 private:
  RobotModel& model_;
  ControllerParams p_;
  GaitScheduler gait_;
  ReferenceGen refgen_;
  FootholdPlanner foot_;
  SwingGenerator swing_;
  std::unique_ptr<SrbdMpc> mpc_;
  WholeBodyQP wbc_;
  GaitState gs_;
  BaseRef ref_;
  SwingRef sw_;
  MpcOutput f_;
  double t_last_mpc_ = -1e9, mpc_us_ = 0.0, yaw_prev_ = 0.0;
  int mpc_fails_ = 0, mpc_solves_ = 0;
};
}  // namespace loco
