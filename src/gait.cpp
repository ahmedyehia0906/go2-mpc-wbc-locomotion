#include "loco/gait.hpp"
#include <cmath>

namespace loco {
double GaitScheduler::phase(double t, int leg) const {
  double ph = std::fmod((t - t0_) / p_.period + p_.offset[leg], 1.0);
  return ph < 0.0 ? ph + 1.0 : ph;
}

void GaitScheduler::update(double t, int N, double dt_mpc, GaitState& g) const {
  const double beta = p_.duty;
  g.t_stance = beta * p_.period;
  g.t_swing = (1.0 - beta) * p_.period;
  g.table.resize(kLegs, N);
  for (int i = 0; i < kLegs; ++i) {
    if (beta >= 1.0) {                               // stand: always in contact
      g.contact[i] = true; g.stance_phase[i] = 0.0; g.swing_phase[i] = 0.0; g.time_left[i] = 1e9;
      for (int k = 0; k < N; ++k) g.table(i, k) = 1;
      continue;
    }
    const double ph = phase(t, i);
    g.contact[i] = ph < beta;
    if (g.contact[i]) {
      g.stance_phase[i] = ph / beta;  g.swing_phase[i] = 0.0;
      g.time_left[i] = (beta - ph) * p_.period;
    } else {
      g.stance_phase[i] = 0.0;  g.swing_phase[i] = (ph - beta) / (1.0 - beta);
      g.time_left[i] = (1.0 - ph) * p_.period;
    }
    for (int k = 0; k < N; ++k) g.table(i, k) = phase(t + k * dt_mpc, i) < beta ? 1 : 0;
  }
}
}  // namespace loco
