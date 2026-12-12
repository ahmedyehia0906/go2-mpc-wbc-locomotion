"""Command-line parameter override & sweep runner for the Go2 MPC + WBC stack.

Run with overrides (config/walk.yaml is left unmodified):
    python scripts/tune.py controller.mpc_rate_hz=50 wbc.kp_swing=300
Sweep a parameter and compare metrics:
    python scripts/tune.py --sweep mpc.solver=osqp,proxqp
    python scripts/tune.py --sweep controller.mpc_rate_hz=200,100,50,25
"""
import argparse
import copy
import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_run import plot_run  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SIM = ROOT / "build" / "sim_main"


def set_key(cfg, dotted, value):
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = yaml.safe_load(value)


def run(cfg, name, plot=True):
    cfg = copy.deepcopy(cfg)
    cfg["name"] = name
    (ROOT / "logs").mkdir(exist_ok=True)
    cfg_path = ROOT / "logs" / f"{name}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    proc = subprocess.run([str(SIM), str(cfg_path)], cwd=ROOT, capture_output=True, text=True)
    metrics = None
    for line in proc.stdout.splitlines():
        if line.startswith("METRICS "):
            metrics = json.loads(line[len("METRICS "):])
    if metrics is None:
        print(proc.stdout, proc.stderr, sep="\n")
        raise SystemExit(f"run '{name}' produced no METRICS line (exit code {proc.returncode})")
    if plot:
        metrics["png"] = plot_run(ROOT / "logs" / f"{name}.csv")
    return metrics


def table(rows):
    cols = ["name", "pass", "fell", "wbc_hz", "max_rot_deg", "max_z_mm", "rms_vel",
            "final_x", "fails", "mpc_fails", "p50_us", "p99_us"]
    cols = [c for c in cols if all(c in r for r in rows)]
    w = {c: max(len(c), *(len(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c])) for r in rows)) for c in cols}
    fmt = lambda c, v: (f"{v:.3f}" if isinstance(v, float) else str(v)).rjust(w[c])
    print("  ".join(c.rjust(w[c]) for c in cols))
    for r in rows:
        print("  ".join(fmt(c, r[c]) for c in cols))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("overrides", nargs="*", help="key=value, e.g. mpc.solver=proxqp")
    ap.add_argument("--config", default=str(ROOT / "config" / "walk.yaml"))
    ap.add_argument("--sweep", help="key=v1,v2,v3: run one simulation per value")
    ap.add_argument("--name", help="run name (default: derived from overrides)")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    if not SIM.exists():
        raise SystemExit(f"{SIM} not found: build first (cmake --build build -j2)")
    base = yaml.safe_load(Path(args.config).read_text())
    for ov in args.overrides:
        k, v = ov.split("=", 1)
        set_key(base, k, v)
    tag = re.sub(r"[^A-Za-z0-9_-]+", "-", "_".join(o.replace(".", "-") for o in args.overrides)).strip("-")[:60]

    rows = []
    if args.sweep:
        key, values = args.sweep.split("=", 1)
        for v in values.split(","):
            cfg = copy.deepcopy(base)
            set_key(cfg, key, v)
            safe_v = re.sub(r"[^A-Za-z0-9_-]+", "-", v.replace(".", "p"))
            name = args.name or f"sweep_{key.replace('.', '-')}-{safe_v}" + (f"_{tag}" if tag else "")
            rows.append(run(cfg, name, plot=not args.no_plot))
            print(f"  done: {name}")
    else:
        rows.append(run(base, args.name or (f"tune_{tag}" if tag else base.get("name", "walk")), plot=not args.no_plot))
    print()
    table(rows)
    if not args.no_plot:
        print("\nplots:", *[r["png"] for r in rows], sep="\n  ")


if __name__ == "__main__":
    main()
