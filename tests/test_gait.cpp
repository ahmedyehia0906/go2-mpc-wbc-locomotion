#include <gtest/gtest.h>
#include "loco/gait.hpp"
#include "loco/swing.hpp"
using namespace loco;

static GaitParams trot() {
  GaitParams g; g.name = "trot"; g.period = 0.5; g.duty = 0.5; g.offset = {0.0, 0.5, 0.5, 0.0};
  return g;
}

TEST(Gait, TrotDiagonalsShareContact) {
  GaitScheduler s; s.set(trot(), 0.0);
  GaitState g;
  for (double t = 0.0; t < 1.0; t += 0.013) {
    s.update(t, 10, 0.03, g);
    EXPECT_EQ(g.contact[0], g.contact[3]);   // FL with RR
    EXPECT_EQ(g.contact[1], g.contact[2]);   // FR with RL
    EXPECT_NE(g.contact[0], g.contact[1]);   // the two pairs alternate
  }
}

TEST(Gait, TableHasDutyTimesN) {
  GaitScheduler s; s.set(trot(), 0.0);
  GaitState g;
  s.update(0.1, 20, 0.025, g);                // horizon = one full period
  for (int i = 0; i < 4; ++i) EXPECT_NEAR(g.table.row(i).sum(), 10, 1);
}

TEST(Gait, StandIsAlwaysContact) {
  GaitScheduler s;                            // default = stand
  GaitState g;
  s.update(3.7, 10, 0.03, g);
  for (int i = 0; i < 4; ++i) { EXPECT_TRUE(g.contact[i]); EXPECT_EQ(g.table.row(i).sum(), 10); }
}

TEST(Swing, DerivativesMatchFiniteDifferences) {
  SwingGenerator sw(0.08);
  const Vec3 p0(0.1, 0.2, 0.02), pf(0.2, 0.15, 0.02);
  const double T = 0.25, h = 1e-6;
  for (double s : {0.1, 0.3, 0.6, 0.9}) {
    Vec3 p, v, a, p2, v2, a2;
    sw.evaluate(p0, pf, s, T, p, v, a);
    sw.evaluate(p0, pf, s + h / T, T, p2, v2, a2);   // advance time by h
    EXPECT_LT(((p2 - p) / h - v).norm(), 1e-3);
    EXPECT_LT(((v2 - v) / h - a).norm(), 1e-2);
  }
}

TEST(Swing, StartsAndEndsAtRestAndReachesApex) {
  SwingGenerator sw(0.08);
  const Vec3 p0(0, 0, 0.02), pf(0.1, 0, 0.02);
  Vec3 p, v, a;
  sw.evaluate(p0, pf, 0.0, 0.25, p, v, a);  EXPECT_LT(v.norm(), 1e-12);  EXPECT_TRUE(p.isApprox(p0));
  sw.evaluate(p0, pf, 1.0, 0.25, p, v, a);  EXPECT_LT(v.norm(), 1e-12);  EXPECT_TRUE(p.isApprox(pf));
  sw.evaluate(p0, pf, 0.5, 0.25, p, v, a);  EXPECT_NEAR(p.z(), 0.10, 1e-12);
}
