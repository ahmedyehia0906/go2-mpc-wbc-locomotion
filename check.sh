#!/usr/bin/env bash
# Configure, build, run all unit tests, execute the MuJoCo locomotion simulation, and plot results.
#   conda activate go2-loco && ./check.sh
set -euo pipefail
cd "$(dirname "$0")"

if [[ -z "${CONDA_PREFIX:-}" ]]; then
  echo "Activate the conda/mamba environment first (e.g., conda activate go2-loco)"
  exit 1
fi

JOBS="${JOBS:-2}"   # Pinocchio templates use ~2 GB RAM per compile job; set JOBS=1 on low-RAM machines

echo "== 1/4 configure"
cmake -S . -B build -G Ninja -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" -Wno-dev > build_configure.log 2>&1 \
  || { cat build_configure.log; exit 1; }

echo "== 2/4 build (-j$JOBS)"
cmake --build build -j"$JOBS"

echo "== 3/4 unit tests"
ctest --test-dir build --output-on-failure

echo "== 4/4 locomotion simulation & plot"
out=$(./build/sim_main config/walk.yaml 2>&1) || true
echo "$out" | grep -v '^METRICS'
python scripts/plot_run.py logs/walk.csv
grep -q "RESULT: PASS" <<< "$out" || { echo "SIMULATION FAILED"; exit 1; }

echo
echo "ALL CHECKS PASSED."
echo "  Plot:   logs/walk.png"
echo "  Replay: python scripts/replay.py logs/walk_qpos.csv"
