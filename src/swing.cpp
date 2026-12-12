#include "loco/swing.hpp"
#include <algorithm>

namespace loco {
namespace {
inline void smoothstep(double s, double& b, double& db, double& ddb) {
  b = 3 * s * s - 2 * s * s * s;
  db = 6 * s - 6 * s * s;
  ddb = 6 - 12 * s;
}
}  // namespace

void SwingGenerator::evaluate(const Vec3& p0, const Vec3& pf, double s, double T,
                              Vec3& p, Vec3& v, Vec3& a) const {
  s = std::clamp(s, 0.0, 1.0);
  double b, db, ddb;
  smoothstep(s, b, db, ddb);
  const Vec3 d = pf - p0;
  p = p0 + d * b;                    // x, y (z overwritten below)
  v = d * db / T;
  a = d * ddb / (T * T);
  // z: rise to apex over the first half, descend to the target over the second
  const bool up = s < 0.5;
  const double sz = up ? 2 * s : 2 * s - 1;
  double bz, dbz, ddbz;
  smoothstep(sz, bz, dbz, ddbz);
  const double z0 = up ? p0.z() : p0.z() + h_;
  const double dz = up ? h_ : pf.z() - (p0.z() + h_);
  p.z() = z0 + dz * bz;
  v.z() = dz * dbz * 2.0 / T;         // d(sz)/dt = 2/T
  a.z() = dz * ddbz * 4.0 / (T * T);
}

SwingRef SwingGenerator::update(const GaitState& g, const Footholds& fh) const {
  SwingRef r;
  for (int i = 0; i < kLegs; ++i) {
    if (g.contact[i]) { r.p[i] = fh.liftoff[i]; continue; }
    evaluate(fh.liftoff[i], fh.target[i], g.swing_phase[i], g.t_swing, r.p[i], r.v[i], r.a[i]);
  }
  return r;
}
}  // namespace loco
