"""Plot simulation telemetry:
    python scripts/plot_run.py [logs/walk.csv]
Generates velocity tracking, attitude, height, ground reaction forces, and QP solve-time panels.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LEGS = ["FL", "FR", "RL", "RR"]


def plot_run(csv_path, png_path=None, t_start=1.001):
    df = pd.read_csv(csv_path)
    df = df[df.t > t_start]
    fig, ax = plt.subplots(6, 1, sharex=True, figsize=(10, 13.5))

    ax[0].plot(df.t, df.cmd_vx, "--", label="cmd vx")
    ax[0].plot(df.t, df.vbx, lw=0.8, label="vx (body)")
    ax[0].plot(df.t, df.cmd_vy, "--", label="cmd vy")
    ax[0].plot(df.t, df.vby, lw=0.8, label="vy (body)")
    ax[0].set_ylabel("Vel [m/s]")

    ax[1].plot(df.t, df.cmd_wz, "--", label="cmd yaw rate")
    ax[1].plot(df.t, df.wz, lw=0.8, label="yaw rate")
    ax[1].set_ylabel("Yaw rate [rad/s]")

    ax[2].plot(df.t, np.degrees(df.ref_roll), "--", label="roll ref")
    ax[2].plot(df.t, np.degrees(df.roll), label="roll")
    ax[2].plot(df.t, np.degrees(df.ref_pitch), "--", label="pitch ref")
    ax[2].plot(df.t, np.degrees(df.pitch), label="pitch")
    ax[2].set_ylabel("Attitude [deg]")

    ax[3].plot(df.t, 1000 * df.ref_pz, "--", label="height ref")
    ax[3].plot(df.t, 1000 * df.pz, label="height")
    ax[3].set_ylabel("Height [mm]")

    for leg in LEGS:
        ax[4].plot(df.t, df[f"fz_{leg}"], lw=0.8, label=f"fz {leg}")
    if "fref_FL" in df:
        ax[4].plot(df.t, df.fref_FL, "k--", lw=0.6, label="fz FL (MPC ref)")
    ax[4].set_ylabel("GRF [N]")

    ax[5].plot(df.t, df.wbc_us, lw=0.5, label="WBC tick")
    if "mpc_us" in df and df.mpc_us.max() > 0:
        ax[5].plot(df.t, df.mpc_us, lw=0.8, label="MPC solve")
    ax[5].set_yscale("log")
    ax[5].set_ylabel("Solve time [µs]")
    ax[5].set_xlabel("Time [s]")

    for a in ax:
        a.grid(alpha=0.3)
        a.legend(loc="upper right", fontsize=8, ncol=2)

    fig.suptitle(f"Unitree Go2 Convex MPC + WBC — {Path(csv_path).stem}")
    fig.tight_layout()
    png_path = png_path or str(Path(csv_path).with_suffix(".png"))
    fig.savefig(png_path, dpi=140)
    plt.close(fig)
    return png_path


if __name__ == "__main__":
    print("wrote", plot_run(sys.argv[1] if len(sys.argv) > 1 else "logs/walk.csv"))
