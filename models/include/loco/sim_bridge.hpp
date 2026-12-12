#pragma once
// The only code that reads or writes MuJoCo's mjData.
#include <mujoco/mujoco.h>
#include <array>
#include <random>
#include "loco/types.hpp"

namespace loco {
struct NoiseParams {            // standard deviations of white noise added by read()
  double gyro = 0.0;            // rad/s
  double acc = 0.0;             // m/s^2
  Vec3 acc_bias = Vec3::Zero(); // m/s^2, constant
  double orientation = 0.0;     // rad, error of the IMU's orientation output
  double q = 0.0;               // rad, joint encoders
  double dq = 0.0;              // rad/s, joint velocities
  unsigned seed = 1;
};

class SimBridge {
 public:
  explicit SimBridge(const mjModel* m);
  RobotState truth(const mjModel* m, const mjData* d) const;   // exact state
  // What the robot's sensors report: IMU (orientation, gyro, accelerometer) and joints, with noise.
  // p and v are NOT measured on a real robot: read() returns them as zero.
  RobotState read(const mjModel* m, const mjData* d);
  void setNoise(const NoiseParams& n) { noise_ = n; rng_.seed(n.seed); }
  void write(const mjModel* m, mjData* d, const Vec12& tau) const;
  void push(const mjModel* m, mjData* d, const Vec3& f_world) const;
  // Joint-space PD, used only to get the robot standing at start-up.
  Vec12 pdTorque(const RobotState& s, const Vec12& q_des, double kp, double kd) const;
  Vec12 torqueLimits(const mjModel* m) const;   // +- limit per joint, our order
  // Feedforward that cancels the joint damping and dry friction modelled in go2.xml.
  // The controller's rigid-body model has neither, so without it every motion lags.
  Vec12 frictionCompensation(const mjModel* m, const RobotState& s) const;

 private:
  std::array<int, 12> qadr_{}, vadr_{}, act_{};
  int gyro_adr_ = -1, acc_adr_ = -1, base_body_ = -1;
  NoiseParams noise_;
  std::mt19937 rng_{1};
  std::normal_distribution<double> gauss_{0.0, 1.0};
  Vec3 randn3() { return Vec3(gauss_(rng_), gauss_(rng_), gauss_(rng_)); }
};
}  // namespace loco
