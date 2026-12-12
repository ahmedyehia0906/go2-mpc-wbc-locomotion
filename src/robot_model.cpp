#include "loco/robot_model.hpp"

#include <pinocchio/algorithm/center-of-mass.hpp>
#include <pinocchio/algorithm/centroidal.hpp>
#include <pinocchio/algorithm/crba.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/parsers/mjcf.hpp>
#include <stdexcept>

namespace loco {
namespace {
Mat3 skew3(const Vec3& a) {
  Mat3 S;
  S << 0, -a.z(), a.y(), a.z(), 0, -a.x(), -a.y(), a.x(), 0;
  return S;
}
const char* kLeg[4] = {"FL", "FR", "RL", "RR"};
const char* kPart[3] = {"hip", "thigh", "calf"};
}  // namespace

RobotModel::RobotModel(const std::string& mjcf_path) {
  // Same file as the simulator, so masses and inertias match exactly.
  pinocchio::mjcf::buildModel(mjcf_path, model_);   // the <freejoint> becomes a free-flyer
  if (model_.nq != 19 || model_.nv != 18) throw std::runtime_error("RobotModel: expected nq=19, nv=18");
  // The parser places the free joint at the base body's initial pos (0, 0, 0.445 in go2.xml).
  // MuJoCo's qpos[0:3] is the absolute base position, so remove that offset.
  model_.jointPlacements[1] = pinocchio::SE3::Identity();

  for (int l = 0; l < 4; ++l) {
    for (int k = 0; k < 3; ++k) {
      const std::string name = std::string(kLeg[l]) + "_" + kPart[k] + "_joint";
      if (!model_.existJointName(name)) throw std::runtime_error("RobotModel: no joint " + name);
      const auto jid = model_.getJointId(name);
      idx_q_[3 * l + k] = model_.joints[jid].idx_q();
      idx_v_[3 * l + k] = model_.joints[jid].idx_v();
    }
    // MJCF feet are geoms, not frames: add a frame at each foot sphere centre.
    // In go2.xml the foot sphere sits at (-0.002, 0, -0.213) in the calf body.
    const std::string calf = std::string(kLeg[l]) + "_calf";
    const auto calf_frame = model_.getFrameId(calf);
    const auto calf_joint = model_.frames[calf_frame].parentJoint;
    const pinocchio::SE3 placement = model_.frames[calf_frame].placement *
        pinocchio::SE3(Mat3::Identity(), Vec3(-0.002, 0.0, -0.213));
    foot_[l] = model_.addFrame(pinocchio::Frame(std::string(kLeg[l]) + "_foot", calf_joint, calf_frame,
                                                placement, pinocchio::OP_FRAME));
  }
  base_ = model_.getFrameId("base");
  data_ = pinocchio::Data(model_);  // create Data AFTER adding frames
  q_ = pinocchio::neutral(model_);
  v_ = Eigen::VectorXd::Zero(model_.nv);
  mass_ = pinocchio::computeTotalMass(model_);
}

void RobotModel::update(const RobotState& x) {
  const Mat3 R = x.R();
  q_.head<3>() = x.p;
  q_.segment<4>(3) << x.quat.x(), x.quat.y(), x.quat.z(), x.quat.w();  // Pinocchio: x,y,z,w
  v_.head<3>() = R.transpose() * x.v;                                   // free-flyer: body frame
  v_.segment<3>(3) = R.transpose() * x.omega;
  for (int i = 0; i < 12; ++i) {
    q_[idx_q_[i]] = x.q[i];
    v_[idx_v_[i]] = x.dq[i];
  }
  pinocchio::computeJointJacobians(model_, data_, q_);
  pinocchio::forwardKinematics(model_, data_, q_, v_, Eigen::VectorXd::Zero(model_.nv));  // a = 0
  pinocchio::updateFramePlacements(model_, data_);
  pinocchio::centerOfMass(model_, data_, q_, v_, false);
  pinocchio::crba(model_, data_, q_);
  data_.M.triangularView<Eigen::StrictlyLower>() = data_.M.transpose().triangularView<Eigen::StrictlyLower>();
  pinocchio::nonLinearEffects(model_, data_, q_, v_);
}

Mat3 RobotModel::bodyInertia() {
  Eigen::VectorXd q = q_;
  q.segment<4>(3) << 0, 0, 0, 1;                         // base at identity orientation
  pinocchio::Data d(model_);
  pinocchio::ccrba(model_, d, q, Eigen::VectorXd::Zero(model_.nv));
  return d.Ig.inertia().matrix();
}

Vec3 RobotModel::footPos(int leg) const { return data_.oMf[foot_[leg]].translation(); }

Vec3 RobotModel::footVel(int leg) const {
  return pinocchio::getFrameVelocity(model_, data_, foot_[leg], pinocchio::LOCAL_WORLD_ALIGNED).linear();
}

Eigen::Matrix<double, 3, Eigen::Dynamic> RobotModel::footJacobian(int leg) {
  Eigen::Matrix<double, 6, Eigen::Dynamic> J = Eigen::MatrixXd::Zero(6, model_.nv);
  pinocchio::getFrameJacobian(model_, data_, foot_[leg], pinocchio::LOCAL_WORLD_ALIGNED, J);
  return J.topRows<3>();
}

void RobotModel::contactKinematics(int leg, Vec3& rel_pos, Vec3& rel_vel_joints) {
  Eigen::Matrix<double, 6, Eigen::Dynamic> J = Eigen::MatrixXd::Zero(6, model_.nv);
  pinocchio::getFrameJacobian(model_, data_, foot_[leg], pinocchio::LOCAL_WORLD_ALIGNED, J);
  const Vec3 down(0.0, 0.0, -foot_radius_);                 // centre -> contact point (flat ground)
  // contact-point velocity = centre velocity + omega_calf x down  ->  J_c = J_lin - [down]x J_ang
  const Eigen::Matrix<double, 3, Eigen::Dynamic> Jc = J.topRows<3>() - skew3(down) * J.bottomRows<3>();
  rel_pos = footPos(leg) + down - q_.head<3>();
  rel_vel_joints = Jc.rightCols(12) * v_.tail(12);          // joint columns only: base motion excluded
}

Vec3 RobotModel::footJdotV(int leg) const {
  return pinocchio::getFrameClassicalAcceleration(model_, data_, foot_[leg],
                                                  pinocchio::LOCAL_WORLD_ALIGNED).linear();
}

Eigen::Matrix<double, 6, Eigen::Dynamic> RobotModel::baseJacobian() {
  Eigen::Matrix<double, 6, Eigen::Dynamic> J = Eigen::MatrixXd::Zero(6, model_.nv);
  pinocchio::getFrameJacobian(model_, data_, base_, pinocchio::LOCAL_WORLD_ALIGNED, J);
  return J;
}

Eigen::Matrix<double, 6, 1> RobotModel::baseJdotV() const {
  return pinocchio::getFrameClassicalAcceleration(model_, data_, base_, pinocchio::LOCAL_WORLD_ALIGNED)
      .toVector();
}

Vec12 RobotModel::toOurOrder(const Eigen::VectorXd& joint_part_pin) const {
  Vec12 out;
  for (int i = 0; i < 12; ++i) out[i] = joint_part_pin[idx_v_[i] - 6];
  return out;
}

Vec12 RobotModel::toPinOrder(const Vec12& ours) const {
  Vec12 out;
  for (int i = 0; i < 12; ++i) out[idx_v_[i] - 6] = ours[i];
  return out;
}
}  // namespace loco
