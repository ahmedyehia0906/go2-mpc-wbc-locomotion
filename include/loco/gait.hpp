#pragma once
// Periodic gait clock: which feet should be on the ground, now and over the MPC horizon.
#include <array>
#include <string>
#include "loco/types.hpp"

namespace loco {
struct GaitParams {
  std::string name = "stand";
  double period = 0.5;                          // s, one full cycle
  double duty = 1.0;                            // fraction of the cycle a foot is in stance
  std::array<double, kLegs> offset{{0, 0, 0, 0}};  // phase offset per leg, FL FR RL RR
};

class GaitScheduler {
 public:
  explicit GaitScheduler(const GaitParams& p = {}) : p_(p) {}
  // Switch gait. The new gait's clock starts at t_now, so every leg begins at its offset.
  void set(const GaitParams& p, double t_now) { p_ = p; t0_ = t_now; }
  const GaitParams& params() const { return p_; }
  void update(double t, int N, double dt_mpc, GaitState& out) const;
  double phase(double t, int leg) const;        // 0..1

 private:
  GaitParams p_;
  double t0_ = 0.0;
};
}  // namespace loco
