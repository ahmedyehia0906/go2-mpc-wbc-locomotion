#pragma once
// Shared data types. World frame unless a name ends in _b (body frame).
// Leg order everywhere outside sim_bridge/robot_model: 0 FL, 1 FR, 2 RL, 3 RR,
// and inside a leg: hip (abduction), thigh, calf.
#include <Eigen/Dense>
#include <array>

namespace loco {
using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using Vec12 = Eigen::Matrix<double, 12, 1>;
constexpr int kLegs = 4;

struct RobotState {
  double t = 0.0;
  Vec3 p = Vec3::Zero();                                    // base position (world)
  Vec3 v = Vec3::Zero();                                    // base linear velocity (world)
  Eigen::Quaterniond quat = Eigen::Quaterniond::Identity();  // base orientation
  Vec3 omega = Vec3::Zero();                                // base angular velocity (world)
  Vec12 q = Vec12::Zero();                                  // joint angles, our leg order
  Vec12 dq = Vec12::Zero();                                 // joint velocities
  Vec3 acc_b = Vec3::Zero();                                // IMU specific force (body)
  Vec3 gyro_b = Vec3::Zero();                               // IMU angular rate (body)
  Mat3 R() const { return quat.toRotationMatrix(); }
};

struct GaitState {                       // from the gait scheduler (M3); M2 uses all-true contact
  std::array<bool, kLegs> contact{{true, true, true, true}};   // planned contact now
  std::array<double, kLegs> swing_phase{};                     // 0..1 while swinging
  std::array<double, kLegs> stance_phase{};                    // 0..1 while in stance
  std::array<double, kLegs> time_left{};                       // s until this phase ends
  double t_swing = 0.25, t_stance = 0.25;                       // s
  Eigen::Matrix<int, kLegs, Eigen::Dynamic> table;              // planned contact over the MPC horizon
};

struct Command {                         // velocity command, body heading frame
  double vx = 0.0, vy = 0.0, wz = 0.0;
};

struct Footholds {
  std::array<Vec3, kLegs> liftoff{};     // where each foot left the ground
  std::array<Vec3, kLegs> target{};      // where it should land (world)
};

struct SwingRef {                        // filled from M3 on
  std::array<Vec3, kLegs> p{}, v{}, a{};
};

struct BaseRef {                         // what the WBC base tasks track
  Vec3 p = Vec3::Zero(), v = Vec3::Zero(), a = Vec3::Zero();
  Mat3 R = Mat3::Identity();
  Vec3 omega = Vec3::Zero();
  Vec3 domega = Vec3::Zero();             // angular acceleration feedforward
  Eigen::MatrixXd X;                      // 13 x N state reference for the MPC (M4)
};

struct MpcOutput {                       // M2/M3: filled by hand; M4: from the MPC
  Vec12 f = Vec12::Zero();                // ground forces on the robot, world axes
  bool ok = false;
  double solve_us = 0.0;
};

struct WbcOutput {
  Vec12 tau = Vec12::Zero();             // our joint order
  Vec12 lambda = Vec12::Zero();          // contact forces on the robot, world axes
  bool ok = false;
  int status = -1;
};
}  // namespace loco
