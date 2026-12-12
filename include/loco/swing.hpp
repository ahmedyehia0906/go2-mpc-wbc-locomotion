#pragma once
// Swing-foot trajectory: smoothstep in x-y, up-then-down in z, analytic velocity and acceleration.
#include "loco/types.hpp"

namespace loco {
class SwingGenerator {
 public:
  explicit SwingGenerator(double apex_height = 0.08) : h_(apex_height) {}
  // s = swing phase in [0,1], T = swing duration (s). Outputs p, v, a in the world frame.
  void evaluate(const Vec3& p0, const Vec3& pf, double s, double T, Vec3& p, Vec3& v, Vec3& a) const;
  // Fill a SwingRef for every leg that is swinging.
  SwingRef update(const GaitState& g, const Footholds& fh) const;
  void setApex(double h) { h_ = h; }

 private:
  double h_;
};
}  // namespace loco
