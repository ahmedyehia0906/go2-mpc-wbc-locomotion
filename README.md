# Unitree Go2 Convex MPC + Whole-Body QP Locomotion (`go2-mpc-wbc-locomotion`)

A **C++17** dynamic locomotion controller for the **Unitree Go2** quadruped simulated in **MuJoCo**, combining a **100 Hz Convex Single-Rigid-Body MPC** (**OSQP / ProxQP**) with a **1000 Hz Whole-Body Controller QP** (**ProxQP**) and full rigid-body dynamics (**Pinocchio**).

The robot executes multi-directional velocity tracking (forward trotting at 0.5 m/s, curved turns, lateral side-stepping) and recovers from a 40 N external lateral push with **zero MPC or WBC solver failures**.

| Multi-Directional Locomotion (Forward, Curved Turn & Side-Step) | 40 N Push Recovery (0.5× Slow-Mo, 3D Force Vector) |
| :---: | :---: |
| ![Locomotion Demo](docs/locomotion.gif) | ![Push Recovery Demo](docs/push_recovery.gif) |

<details>
<summary><b>Watch full 18 s end-to-end sequence (trot → walk → turn → side-step → push → stand)</b></summary>
<p align="center">
  <img src="docs/demo.gif" alt="Unitree Go2 Full Locomotion Sequence" width="720"/>
</p>
</details>

---

## Architecture

The controller runs closed-loop against headless 1000 Hz MuJoCo physics (`libmujoco`) with no offline trajectory precomputation:

```mermaid
flowchart LR
    CMD["Velocity Command<br/>(vx, vy, wz)"] --> REF["Reference Generator<br/>(Ramped SE(2) Horizon)"]
    GAIT["Periodic Gait Clock<br/>(Contact Schedule)"] --> FH["Raibert + Capture-Point<br/>Foothold Planner"]
    GAIT --> MPC["Convex SRBD MPC<br/>100 Hz (OSQP / ProxQP)"]
    REF --> MPC
    FH --> MPC
    FH --> SW["3D Swing Trajectory<br/>Generator"]
    MPC -->|"Optimal GRFs f* (12D)"| WBC["Whole-Body QP (WBC)<br/>1000 Hz (ProxQP + Pinocchio)"]
    SW --> WBC
    REF --> WBC
    WBC -->|"Joint Torques τ (12D)"| SIM["MuJoCo Physics<br/>1000 Hz (go2.xml)"]
    SIM -->|"Robot State"| WBC
    SIM -->|"Robot State"| MPC
```

**Why a simplified model for planning?** The MPC plans on a single-rigid-body (SRBD) model: the whole robot is lumped into one rigid trunk with mass and inertia, the legs are treated as massless, and each stance foot is a point that pushes on the ground. The whole-body QP then makes those forces physically possible on the full model.

<p align="center">
  <img src="docs/srbd_explainer.gif" alt="Single-rigid-body model: one rigid trunk pushed by four foot forces, planned by MPC and realised by the whole-body QP" width="720"/>
</p>

### Control Modules
- **Gait Scheduler** (`src/gait.cpp`): Phase-offset periodic contact clock supporting `trot`, `walk`, `pace`, `bound`, and `stand`, generating both current contact states and the $4 \times N$ contact table over the MPC horizon.
- **Foothold Planner** (`src/foothold.cpp`): Closed-form **Raibert heuristic + linear inverted pendulum capture-point feedback + centripetal turning compensation**, clamped to kinematic reach.
- **Convex SRBD MPC** (`src/srbd_mpc.cpp`): 13-state single-rigid-body dynamics discretized via exact zero-order hold matrix exponential (`M.exp()`). Solves a condensed QP over $N = 10$ steps ($0.30\text{ s}$ horizon, 120 force variables) subject to linearized friction pyramids ($\mu = 0.6$), unilateral normal forces, and zero swing-leg force constraints. Supports both **OSQP** (`OsqpEigen`) and **ProxQP**.
- **Whole-Body Controller (WBC)** (`src/wbc.cpp`): Warm-started dense **ProxQP** (30 variables: $\dot{v} \in \mathbb{R}^{18}, \lambda \in \mathbb{R}^{12}$) using **Pinocchio** (`go2.xml`) for $M(q)$, $h(q, v)$, and foot/base Jacobians. Enforces floating-base dynamics, stance zero-acceleration, friction pyramids, and actuator torque limits while tracking body pose, swing-foot accelerations, and MPC ground reaction forces.

---

## Quick Start

### 1. Prerequisites
Install [Miniforge / Mamba](https://github.com/conda-forge/miniforge) or [Miniconda](https://docs.conda.io/en/latest/miniconda.html) (Linux x86\_64 recommended).

### 2. Create the Environment
Using **mamba** (recommended for speed):
```bash
mamba env create -f environment.yml
mamba activate go2-loco
```
Or using **conda**:
```bash
conda env create -f environment.yml
conda activate go2-loco
```

### 3. Build, Test, and Run (One Command)
```bash
./check.sh
```
This configures CMake with Ninja, compiles the C++17 library and binaries, runs all **23 GoogleTest unit tests**, executes the 18-second MuJoCo locomotion scenario (`config/walk.yaml`), and generates `logs/walk.png`.

*(Note: Pinocchio template compilation uses ~2 GB RAM per job. On low-RAM machines, run `JOBS=1 ./check.sh`.)*

---

## Manual Usage

### Build & Run Unit Tests
```bash
cmake -S . -B build -G Ninja -DCMAKE_PREFIX_PATH="$CONDA_PREFIX"
cmake --build build -j2
ctest --test-dir build --output-on-failure
```

### Run the Simulation
```bash
./build/sim_main config/walk.yaml
```
Outputs:
- `logs/walk.csv` — full telemetry at 1000 Hz (velocities, attitude, height, ground reaction forces, QP solve times)
- `logs/walk_qpos.csv` — recorded joint/base trajectory at 100 Hz for 3D replay

### Generate Plots
```bash
python scripts/plot_run.py logs/walk.csv
# writes logs/walk.png
```

### Watch in the Interactive 3D MuJoCo Viewer
```bash
python scripts/replay.py logs/walk_qpos.csv          # real-time (1.0x)
python scripts/replay.py logs/walk_qpos.csv 0.5      # slow motion (0.5x)
```
*(Requires a desktop display. Left-drag to rotate, right-drag to pan, scroll to zoom.)*

### Re-record the Animated GIF Demos
```bash
# Full sequence
python scripts/record_demo.py logs/walk_qpos.csv docs/demo.gif

# Locomotion maneuvers only (forward, curved turn, side-step)
python scripts/record_demo.py logs/walk_qpos.csv docs/locomotion.gif --start 3.0 --end 14.0 --speed 1.25 --no-slow-push

# Close-up slow-motion push recovery with 3D force arrow
python scripts/record_demo.py logs/walk_qpos.csv docs/push_recovery.gif --start 14.3 --end 17.0 --speed 0.5 --distance 1.35 --width 576 --height 324 --no-slow-push
```

### Re-render the SRBD Explainer Animation
```bash
python scripts/make_srbd_gif.py   # writes docs/srbd_explainer.gif and docs/srbd_explainer.png (matplotlib + Pillow only)
```

---

## Customizing Trajectories & Parameter Sweeps

All simulation, gait, MPC, and WBC parameters live in [`config/walk.yaml`](config/walk.yaml).

### Editing the Velocity Schedule
Modify `command_schedule` in `config/walk.yaml` (body-frame velocity commands, ramped automatically):
```yaml
command_schedule:
  - { t: 3.0,  vx: 0.5, vy: 0.0, wz: 0.0 }   # forward walk (0.5 m/s)
  - { t: 7.0,  vx: 0.3, vy: 0.0, wz: 0.5 }   # curved left turn
  - { t: 11.0, vx: 0.0, vy: 0.2, wz: 0.0 }   # lateral side-step
  - { t: 14.0, vx: 0.0, vy: 0.0, wz: 0.0 }   # trot in place (40 N push at t=15 s)
```

### CLI Overrides & Sweeps (Without Editing Config)
```bash
# Switch MPC solver from OSQP to ProxQP
python scripts/tune.py mpc.solver=proxqp

# Compare OSQP vs. ProxQP side by side
python scripts/tune.py --sweep mpc.solver=osqp,proxqp

# Sweep MPC re-planning rate
python scripts/tune.py --sweep controller.mpc_rate_hz=200,100,50,25

# Ablation: disable MPC (static mg/n forces) to observe collapse under high w_force
python scripts/tune.py controller.use_mpc=false
```

---

## Verified Benchmark Results

Scenario (`config/walk.yaml`): 18 s closed-loop MuJoCo simulation — stand-up PD $\rightarrow$ trot $\rightarrow$ 0.5 m/s forward $\rightarrow$ curved turn $\rightarrow$ 0.2 m/s side-step $\rightarrow$ 40 N lateral push $\rightarrow$ stand.

| Metric | Result |
|---|---|
| **Unit Tests** | **23 / 23 PASS** (math, MuJoCo bridge, Pinocchio consistency, WBC, gait/swing, SRBD MPC) |
| **Overall Status** | **PASS** (no fall, 0 WBC failures, 0 MPC failures) |
| **Max Base Tilt / Orientation Error** | `1.30°` (RMS `0.50°`) |
| **Max Height Tracking Error** | `5.25 mm` |
| **Velocity Tracking RMS (filtered)** | `0.054 m/s` |
| **WBC QP Solves (ProxQP, 1000 Hz)** | `17,001` solves, `0` failures, median **< 90 µs** |
| **MPC QP Solves (OSQP, 100 Hz)** | `1,701` solves, `0` failures |

![Unitree Go2 Convex MPC + WBC Tracking Results](docs/walk_results.png)

---

## Repository Structure

```text
go2-mpc-wbc-locomotion/
├── apps/
│   └── sim_main.cpp          # Headless 1000 Hz MuJoCo runner, metrics & logging
├── config/
│   └── walk.yaml             # Gait, velocity schedule, push, MPC & WBC parameters
├── docs/
│   ├── locomotion.gif        # Forward walk, curved turn & lateral side-step demo
│   ├── push_recovery.gif     # 40 N lateral push recovery (0.5x slow-mo with 3D force arrow)
│   ├── demo.gif              # Full 18 s end-to-end sequence
│   ├── srbd_explainer.gif    # Animated single-rigid-body (SRBD) model explainer
│   ├── srbd_explainer.png    # Static fallback frame of the explainer
│   └── walk_results.png      # Sample tracking & timing plot
├── include/loco/ & src/
│   ├── types, math           # Shared state structs & SO(3)/quaternion utilities
│   ├── sim_bridge            # MuJoCo I/O, torque limits, friction compensation
│   ├── robot_model           # Pinocchio wrapper (M, h, CoM, Jacobians from go2.xml)
│   ├── gait, swing, foothold # Contact clock, 3D swing curves, Raibert + capture point
│   ├── reference             # Ramped velocity commands & MPC horizon generation
│   ├── srbd_mpc              # Convex SRBD MPC (OSQP & ProxQP backends)
│   ├── wbc                   # Whole-Body QP (warm-started dense ProxQP)
│   ├── controller            # Unified locomotion pipeline
│   └── logger                # Buffered CSV logger
├── models/                   # Unitree Go2 MJCF (MuJoCo Menagerie, BSD-3) + IMU sensors
├── scripts/
│   ├── make_srbd_gif.py      # Renders the SRBD explainer GIF (matplotlib + Pillow)
│   ├── plot_run.py           # Telemetry plotting
│   ├── record_demo.py        # Offscreen MuJoCo GIF recorder
│   ├── replay.py             # MuJoCo 3D viewer playback
│   └── tune.py               # CLI parameter override & sweep dashboard
├── tests/                    # GoogleTest suite (23 unit tests)
├── CMakeLists.txt
├── environment.yml
└── check.sh
```

---

## Engineering & Modeling Notes

- **Consistent Dynamics Model**: Both MuJoCo and Pinocchio load the exact same MJCF (`models/go2.xml`, 15.21 kg). Unit tests verify mass, CoM, foot kinematics, mass matrix $M(q)$, and gravity vector match MuJoCo to numerical precision.
- **Actuator Damping & Friction Compensation**: `go2.xml` models 2 N·m·s/rad joint damping and 0.2 N·m dry friction; feedforward compensation cancels them so the rigid-body QP tracks cleanly without lag.
- **Current-CoM Lever Arms**: The MPC computes foot lever arms relative to the *current* predicted CoM rather than the reference CoM, preventing torque mismatch after external disturbances.
- **ProxQP Warm-Start Tuning**: Tightening ProxQP's infeasibility thresholds (`1e-9`) eliminates false infeasibility flags at stance touchdown transitions, achieving 0 failures across 17,001 consecutive ticks.

## References

1. **Convex SRBD MPC:** J. Di Carlo, P. M. Wensing, B. Katz, G. Bledt, and S. Kim, *"Dynamic Locomotion in the MIT Cheetah 3 Through Convex Model-Predictive Control,"* IEEE/RSJ IROS, 2018.
2. **MPC + Whole-Body Control:** D. Kim, J. Di Carlo, B. Katz, G. Bledt, and S. Kim, *"Highly Dynamic Quadruped Locomotion via Whole-Body Impulse Control and Model Predictive Control,"* arXiv:1909.06586, 2019.
3. **Foothold Heuristic:** M. H. Raibert, *Legged Robots That Balance*, MIT Press, 1986.
4. **Spatial-Vector Dynamics:** R. Featherstone, *Rigid Body Dynamics Algorithms*, Springer, 2008.
5. **Pinocchio:** J. Carpentier et al., *"The Pinocchio C++ Library: A Fast and Flexible Implementation of Rigid Body Dynamics Algorithms and Their Analytical Derivatives,"* IEEE/SICE SII, 2019.
6. **ProxQP:** A. Bambade, S. El-Kazdadi, A. Taylor, and J. Carpentier, *"PROX-QP: Yet Another Quadratic Programming Solver for Robotics and Beyond,"* Robotics: Science and Systems (RSS), 2022.
7. **OSQP:** B. Stellato, G. Banjac, P. Goulart, A. Bemporad, and S. Boyd, *"OSQP: An Operator Splitting Solver for Quadratic Programs,"* Mathematical Programming Computation, 2020.
8. **MuJoCo:** E. Todorov, T. Erez, and Y. Tassa, *"MuJoCo: A Physics Engine for Model-Based Control,"* IEEE/RSJ IROS, 2012.

## License & Acknowledgments

- Robot model (`models/`): Unitree Go2 from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (BSD-3-Clause, see [`models/LICENSE`](models/LICENSE)).
