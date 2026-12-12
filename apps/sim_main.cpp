// Headless MuJoCo simulation runner for the Unitree Go2 Convex MPC + Whole-Body QP locomotion stack.
// Usage: ./build/sim_main [config/walk.yaml]
#include <mujoco/mujoco.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "loco/controller.hpp"
#include "loco/logger.hpp"
#include "loco/math.hpp"
#include "loco/robot_model.hpp"
#include "loco/sim_bridge.hpp"

using namespace loco;

namespace {
Vec3 vec3(const YAML::Node& n) { return {n[0].as<double>(), n[1].as<double>(), n[2].as<double>()}; }
struct Push { double start, duration; Vec3 force; };
struct GaitEvent { double t; std::string gait; };
struct CmdEvent { double t; Command cmd; };

WbcParams loadWbc(const YAML::Node& w) {
  WbcParams p;
  if (!w) return p;
  p.mu = w["mu"].as<double>(p.mu);
  p.fz_max = w["fz_max"].as<double>(p.fz_max);
  p.w_rot = w["w_rot"].as<double>(p.w_rot);
  if (w["w_pos"]) p.w_pos = vec3(w["w_pos"]);
  p.w_force = w["w_force"].as<double>(p.w_force);
  p.w_swing = w["w_swing"].as<double>(p.w_swing);
  p.w_contact = w["w_contact"].as<double>(p.w_contact);
  p.eps = w["eps"].as<double>(p.eps);
  p.kp_rot = w["kp_rot"].as<double>(p.kp_rot);
  p.kd_rot = w["kd_rot"].as<double>(p.kd_rot);
  p.kp_pos = w["kp_pos"].as<double>(p.kp_pos);
  p.kd_pos = w["kd_pos"].as<double>(p.kd_pos);
  p.kp_swing = w["kp_swing"].as<double>(p.kp_swing);
  p.kd_swing = w["kd_swing"].as<double>(p.kd_swing);
  return p;
}

MpcParams loadMpc(const YAML::Node& n) {
  MpcParams p;
  if (!n) return p;
  p.N = n["N"].as<int>(p.N);
  p.dt = n["dt"].as<double>(p.dt);
  p.mu = n["mu"].as<double>(p.mu);
  p.fz_max = n["fz_max"].as<double>(p.fz_max);
  p.alpha = n["alpha"].as<double>(p.alpha);
  p.solver = n["solver"].as<std::string>(p.solver);
  if (n["Q"]) for (int i = 0; i < 13; ++i) p.Q[i] = n["Q"][i].as<double>();
  return p;
}

GaitParams loadGait(const YAML::Node& gaits, const std::string& name) {
  GaitParams g;
  g.name = name;
  if (name == "stand") return g;  // duty 1.0 by default
  const YAML::Node n = gaits[name];
  if (!n) throw std::runtime_error("gait '" + name + "' is not defined under gaits:");
  g.period = n["period"].as<double>();
  g.duty = n["duty"].as<double>();
  for (int i = 0; i < 4; ++i) g.offset[i] = n["offsets"][i].as<double>();
  return g;
}

double percentile(std::vector<double> v, double q) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  return v[static_cast<std::size_t>(q * (v.size() - 1))];
}
}  // namespace

int main(int argc, char** argv) {
  const std::string cfg_path = argc > 1 ? argv[1] : "config/walk.yaml";
  YAML::Node cfg;
  try { cfg = YAML::LoadFile(cfg_path); }
  catch (const std::exception& e) {
    std::cerr << "Cannot read config " << cfg_path << ": " << e.what() << "\n";
    return 2;
  }
  const std::string name = cfg["name"].as<std::string>("walk");

  // ---------------- simulator ----------------
  char err[1000] = "";
  mjModel* m = mj_loadXML(cfg["paths"]["scene"].as<std::string>().c_str(), nullptr, err, sizeof(err));
  if (!m) { std::cerr << "MuJoCo: " << err << "\n"; return 1; }
  m->opt.timestep = cfg["sim"]["timestep"].as<double>(0.001);
  mjData* d = mj_makeData(m);
  mj_resetDataKeyframe(m, d, 0);               // 'home' pose
  mju_zero(d->ctrl, m->nu);                    // clear position-keyframe ctrl for torque actuators
  const double dt = m->opt.timestep;
  const double T = cfg["sim"]["duration"].as<double>();
  const bool comp_friction = cfg["sim"]["friction_compensation"].as<bool>(true);
  const double rate_hz = cfg["control"]["rate_hz"].as<double>(1.0 / dt);
  const int decim = std::max(1, static_cast<int>(std::lround(1.0 / (rate_hz * dt))));
  const double dt_ctrl = decim * dt;
  const int log_every = std::max(1, cfg["control"]["log_every"].as<int>(1));

  // ---------------- controller & schedules ----------------
  SimBridge bridge(m);
  RobotModel model(cfg["paths"]["model"].as<std::string>());
  WbcParams wp = loadWbc(cfg["wbc"]);
  wp.tau_max = bridge.torqueLimits(m);

  Vec12 q_stand;
  for (int l = 0; l < 4; ++l)
    for (int k = 0; k < 3; ++k) q_stand[3 * l + k] = cfg["stand"]["q_leg_deg"][k].as<double>() * M_PI / 180.0;
  const double kp = cfg["stand"]["kp"].as<double>(), kd = cfg["stand"]["kd"].as<double>();
  const double pd_time = cfg["stand"]["pd_time"].as<double>();

  std::vector<Push> pushes;
  if (cfg["pushes"])
    for (const auto& p : cfg["pushes"])
      pushes.push_back({p["start"].as<double>(), p["duration"].as<double>(), vec3(p["force"])});

  ControllerParams cp;
  cp.wbc = wp;
  cp.mpc = loadMpc(cfg["mpc"]);
  if (const YAML::Node cc = cfg["controller"]) {
    cp.use_mpc = cc["use_mpc"].as<bool>(cp.use_mpc);
    cp.mpc_rate_hz = cc["mpc_rate_hz"].as<double>(cp.mpc_rate_hz);
    cp.swing_height = cc["swing_height"].as<double>(cp.swing_height);
  }
  if (const YAML::Node rc = cfg["reference"]) {
    cp.ref.height = rc["height"].as<double>(-1.0);
    cp.ref.ramp_lin = rc["ramp_lin"].as<double>(cp.ref.ramp_lin);
    cp.ref.ramp_ang = rc["ramp_ang"].as<double>(cp.ref.ramp_ang);
    cp.ref.max_pos_err = rc["max_pos_err"].as<double>(cp.ref.max_pos_err);
    cp.ref.max_yaw_err = rc["max_yaw_err"].as<double>(cp.ref.max_yaw_err);
  } else {
    cp.ref.height = -1.0;
  }
  if (cfg["foothold"]) cp.foothold.max_reach = cfg["foothold"]["max_reach"].as<double>(cp.foothold.max_reach);

  Controller ctrl(model, cp);
  std::vector<GaitEvent> gait_events;
  if (cfg["gait_schedule"])
    for (const auto& g : cfg["gait_schedule"])
      gait_events.push_back({g["t"].as<double>(), g["gait"].as<std::string>()});
  std::vector<CmdEvent> cmd_events;
  if (cfg["command_schedule"])
    for (const auto& c : cfg["command_schedule"])
      cmd_events.push_back(
          {c["t"].as<double>(), {c["vx"].as<double>(0.0), c["vy"].as<double>(0.0), c["wz"].as<double>(0.0)}});
  std::size_t next_gait = 0;

  // ---------------- logging ----------------
  std::filesystem::create_directories("logs");
  const std::string log_path = "logs/" + name + ".csv";
  const std::string qpos_path = "logs/" + name + "_qpos.csv";
  const std::vector<std::string> cols = {
      "t", "px", "py", "pz", "vx", "vy", "vz", "vbx", "vby", "wz", "roll", "pitch", "yaw",
      "ref_px", "ref_py", "ref_pz", "ref_roll", "ref_pitch", "ref_yaw", "cmd_vx", "cmd_vy", "cmd_wz",
      "c_FL", "c_FR", "c_RL", "c_RR", "fz_FL", "fz_FR", "fz_RL", "fz_RR",
      "fref_FL", "fref_FR", "fref_RL", "fref_RR", "tau_max_abs", "wbc_ok", "wbc_us", "mpc_us"};
  Logger log(log_path, cols, static_cast<std::size_t>(T / dt / log_every) + 10);

  std::cout << "config " << cfg_path << " | run '" << name << "'\n"
            << "physics " << 1.0 / dt << " Hz, WBC " << 1.0 / dt_ctrl << " Hz (every " << decim << " steps), MPC "
            << (cp.use_mpc ? std::to_string(int(cp.mpc_rate_hz)) + " Hz (" + cp.mpc.solver + ")" : std::string("off"))
            << ", friction compensation " << (comp_friction ? "on" : "off") << "\n"
            << "robot mass " << model.mass() << " kg\n";

  // ---------------- simulation loop ----------------
  BaseRef ref;
  WbcOutput u;
  GaitState gs_stand;
  bool started = false, fell = false;
  std::vector<double> solve_us, mpc_us_all;
  std::vector<std::vector<double>> qpos_rows;
  int fails = 0;
  double max_err_rot = 0.0, max_err_z = 0.0, sum_rot2 = 0.0, sum_v2 = 0.0, max_tilt = 0.0;
  long n_err = 0, n_v = 0, step = 0;
  double us = 0.0, vf_x = 0.0, vf_y = 0.0, cf_x = 0.0, cf_y = 0.0;
  Command cmd_target;

  while (d->time < T) {
    const RobotState x = bridge.truth(m, d);
    const double t = x.t;

    if (t < pd_time) {
      u = WbcOutput{};
      u.tau = bridge.pdTorque(x, q_stand, kp, kd);
    } else {
      if (!started) {
        started = true;
        ctrl.start(x);
        std::cout << "controller on at t=" << t << " s, base height " << x.p.z() << " m\n";
      }
      while (next_gait < gait_events.size() && t >= gait_events[next_gait].t) {
        ctrl.setGait(loadGait(cfg["gaits"], gait_events[next_gait].gait), t);
        std::cout << "t=" << t << " s: gait -> " << gait_events[next_gait].gait << "\n";
        ++next_gait;
      }
      for (const auto& e : cmd_events) if (t >= e.t) cmd_target = e.cmd;

      if (step % decim == 0) {
        const auto t0 = std::chrono::steady_clock::now();
        u = ctrl.step(x, cmd_target, dt_ctrl);
        ref = ctrl.reference();
        us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        solve_us.push_back(us);
        if (!u.ok) ++fails;
        if (cp.use_mpc && ctrl.lastMpcUs() > 0) mpc_us_all.push_back(ctrl.lastMpcUs());
      }

      const double e_rot = quatError(Eigen::Quaterniond(ref.R), x.quat).norm();
      max_err_rot = std::max(max_err_rot, e_rot);
      sum_rot2 += e_rot * e_rot;
      ++n_err;
      max_err_z = std::max(max_err_z, std::abs(ref.p.z() - x.p.z()));
      const double tilt = quatError(Eigen::Quaterniond(rotZ(eulerZYX(x.quat).z())), x.quat).norm();
      max_tilt = std::max(max_tilt, tilt);
      if (x.p.z() < 0.15 || tilt > 0.8) fell = true;

      // Low-pass filtered velocity tracking error (tau = 0.25 s averages out gait-cycle sway)
      const Vec3 vb = rotZ(eulerZYX(x.quat).z()).transpose() * x.v;
      const Command& c = ctrl.refgen().command();
      const double a = dt / (0.25 + dt);
      vf_x += a * (vb.x() - vf_x); vf_y += a * (vb.y() - vf_y);
      cf_x += a * (c.vx - cf_x);   cf_y += a * (c.vy - cf_y);
      sum_v2 += std::pow(vf_x - cf_x, 2) + std::pow(vf_y - cf_y, 2);
      ++n_v;
    }

    Vec12 tau = u.tau;
    if (started && comp_friction) tau += bridge.frictionCompensation(m, x);
    bridge.write(m, d, tau);

    Vec3 f_push = Vec3::Zero();
    for (const auto& p : pushes) if (t >= p.start && t < p.start + p.duration) f_push += p.force;
    bridge.push(m, d, f_push);

    mj_step(m, d);
    ++step;

    if (step % log_every == 0) {
      const RobotState s = bridge.truth(m, d);
      const Vec3 rpy = eulerZYX(s.quat), rr = eulerZYX(Eigen::Quaterniond(ref.R));
      const Vec3 vb = rotZ(rpy.z()).transpose() * s.v;
      const GaitState& g = started ? ctrl.gait() : gs_stand;
      const Vec12 fref = started ? ctrl.forces().f : Vec12::Zero();
      const Command c = started ? ctrl.refgen().command() : Command{};
      log.write({s.t, s.p.x(), s.p.y(), s.p.z(), s.v.x(), s.v.y(), s.v.z(), vb.x(), vb.y(), s.omega.z(),
                 rpy.x(), rpy.y(), rpy.z(), ref.p.x(), ref.p.y(), ref.p.z(), rr.x(), rr.y(), rr.z(),
                 c.vx, c.vy, c.wz, double(g.contact[0]), double(g.contact[1]), double(g.contact[2]),
                 double(g.contact[3]), u.lambda[2], u.lambda[5], u.lambda[8], u.lambda[11],
                 fref[2], fref[5], fref[8], fref[11], u.tau.cwiseAbs().maxCoeff(), u.ok ? 1.0 : 0.0,
                 us, started ? ctrl.lastMpcUs() : 0.0});
    }
    if (qpos_rows.size() < static_cast<std::size_t>(d->time * 100.0))
      qpos_rows.emplace_back(d->qpos, d->qpos + m->nq);
  }

  // ---------------- summary ----------------
  const RobotState xf = bridge.truth(m, d);
  const double rms_rot = n_err ? std::sqrt(sum_rot2 / n_err) : 0.0;
  const double rms_v = n_v ? std::sqrt(sum_v2 / n_v) : 0.0;
  const int mpc_fails = ctrl.mpcFails();
  const YAML::Node pc = cfg["pass"];
  const bool pass = !fell && fails == 0 && mpc_fails == 0 &&
                    max_err_rot * 180 / M_PI < pc["max_orientation_error_deg"].as<double>(1e9) &&
                    max_err_z * 1000 < pc["max_height_error_mm"].as<double>(1e9) &&
                    rms_v < pc["max_velocity_rms"].as<double>(1e9);

  std::cout << std::fixed << std::setprecision(3)
            << "final base position (" << xf.p.x() << ", " << xf.p.y() << ", " << xf.p.z() << ") m, max tilt "
            << max_tilt * 180 / M_PI << " deg" << (fell ? "  FELL" : "") << "\n"
            << "orientation error: max " << max_err_rot * 180 / M_PI << " deg, rms " << rms_rot * 180 / M_PI
            << " deg | height error: max " << max_err_z * 1000 << " mm | velocity error rms (filtered) "
            << rms_v << " m/s\n"
            << "WBC solves " << solve_us.size() << ", failed " << fails << ", control tick p50 "
            << percentile(solve_us, 0.5) << " us, p99 " << percentile(solve_us, 0.99) << " us, max "
            << percentile(solve_us, 1.0) << " us\n";
  if (cp.use_mpc)
    std::cout << "MPC solves " << ctrl.mpcSolves() << ", failed " << mpc_fails << ", p50 "
              << percentile(mpc_us_all, 0.5) << " us, p99 " << percentile(mpc_us_all, 0.99) << " us\n";
  std::cout << "logs: " << log_path << ", " << qpos_path << "\n"
            << (pass ? "RESULT: PASS" : "RESULT: FAIL") << "\n";
  std::cout << "METRICS {\"name\":\"" << name << "\",\"pass\":" << (pass ? "true" : "false")
            << ",\"fell\":" << (fell ? "true" : "false") << ",\"final_x\":" << xf.p.x()
            << ",\"final_height\":" << xf.p.z() << ",\"max_tilt_deg\":" << max_tilt * 180 / M_PI
            << ",\"max_rot_deg\":" << max_err_rot * 180 / M_PI << ",\"rms_rot_deg\":" << rms_rot * 180 / M_PI
            << ",\"max_z_mm\":" << max_err_z * 1000 << ",\"rms_vel\":" << rms_v << ",\"fails\":" << fails
            << ",\"mpc_fails\":" << mpc_fails << ",\"p50_us\":" << percentile(solve_us, 0.5)
            << ",\"p99_us\":" << percentile(solve_us, 0.99) << ",\"wbc_hz\":" << 1.0 / dt_ctrl << "}\n";

  log.flush();
  std::ofstream qf(qpos_path);
  for (std::size_t k = 0; k < qpos_rows.size(); ++k) {
    qf << 0.01 * (k + 1);
    for (double v : qpos_rows[k]) qf << "," << v;
    qf << "\n";
  }
  mj_deleteData(d);
  mj_deleteModel(m);
  return pass ? 0 : 1;
}
