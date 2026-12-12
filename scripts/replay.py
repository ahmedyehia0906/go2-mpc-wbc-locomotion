"""Replay a recorded locomotion run in the interactive MuJoCo 3D viewer:
    python scripts/replay.py [logs/walk_qpos.csv] [speed]
Example (half speed):
    python scripts/replay.py logs/walk_qpos.csv 0.5
"""
import sys
import time
import numpy as np
import mujoco
import mujoco.viewer

path = sys.argv[1] if len(sys.argv) > 1 else "logs/walk_qpos.csv"
speed = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
data = np.loadtxt(path, delimiter=",")
t, qpos = data[:, 0], data[:, 1:]

m = mujoco.MjModel.from_xml_path("models/scene.xml")
d = mujoco.MjData(m)
with mujoco.viewer.launch_passive(m, d) as viewer:
    while viewer.is_running():
        start = time.time()
        for k in range(len(t)):
            if not viewer.is_running():
                break
            d.qpos[:] = qpos[k]
            mujoco.mj_forward(m, d)  # kinematics replay of recorded physics run
            viewer.sync()
            time.sleep(max(0.0, (t[k] - t[0]) / speed - (time.time() - start)))
