#pragma once
// Pinocchio wrapper: the robot's kinematics and dynamics, updated once per tick.
#include <pinocchio/multibody/data.hpp>
#include <pinocchio/multibody/model.hpp>
#include <array>
#include <string>
#include "loco/types.hpp"

namespace loco {
class RobotModel {
 public:
  explicit RobotModel(const std::string& mjcf_path);
  void update(const RobotState& x);  // call once per tick before any getter

  int nv() const { return model_.nv; }
  double mass() const { return mass_; }
  double footRadius() const { return foot_radius_; }
  const Eigen::MatrixXd& M() const { return data_.M; }
  const Eigen::VectorXd& h() const { return data_.nle; }
  const Eigen::VectorXd& qPin() const { return q_; }
  const Eigen::VectorXd& vPin() const { return v_; }

  Vec3 footPos(int leg) const;                       // sphere centre, world
  Vec3 footVel(int leg) const;                       // world
  Eigen::Matrix<double, 3, Eigen::Dynamic> footJacobian(int leg);
  Vec3 footJdotV(int leg) const;
  // Kinematics of the foot's contact point (bottom of the sphere) relative to the base, world axes:
  // position p_c - p_base and the velocity it gets from the joints alone (J_c,joints * dq).
  // Used by the state estimator; independent of the base position and velocity in the model.
  void contactKinematics(int leg, Vec3& rel_pos, Vec3& rel_vel_joints);
  Eigen::Matrix<double, 6, Eigen::Dynamic> baseJacobian();   // rows: linear, angular
  Eigen::Matrix<double, 6, 1> baseJdotV() const;
  Vec3 com() const { return data_.com[0]; }
  Vec3 comVel() const { return data_.vcom[0]; }
  Vec3 basePos() const { return q_.head<3>(); }
  // Composite inertia of the whole robot about its CoM, in the base frame, at the current joint angles.
  Mat3 bodyInertia();

  Vec12 toOurOrder(const Eigen::VectorXd& joint_part_pin) const;  // 12 Pinocchio-ordered -> ours
  Vec12 toPinOrder(const Vec12& ours) const;

 private:
  pinocchio::Model model_;
  pinocchio::Data data_;
  Eigen::VectorXd q_, v_;
  std::array<int, 12> idx_q_{}, idx_v_{};
  std::array<pinocchio::FrameIndex, 4> foot_{};
  pinocchio::FrameIndex base_ = 0;
  double mass_ = 0.0, foot_radius_ = 0.022;
};
}  // namespace loco
