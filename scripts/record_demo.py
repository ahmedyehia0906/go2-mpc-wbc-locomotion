"""Render animated GIF demos from a recorded MuJoCo trajectory:
    python scripts/record_demo.py logs/walk_qpos.csv docs/demo.gif
    python scripts/record_demo.py logs/walk_qpos.csv docs/locomotion.gif --start 3.0 --end 14.0 --speed 1.25 --no-slow-push
    python scripts/record_demo.py logs/walk_qpos.csv docs/push_recovery.gif --start 14.3 --end 17.2 --speed 0.5 --distance 1.35 --width 576 --height 324
Draws 3D force arrows for any external pushes defined in config/walk.yaml.
"""
import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import mujoco
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont


def phase_label(t: float, pushing: bool, speed: float):
    tag = f"  ({speed:g}x)" if speed < 0.99 else ""
    if pushing:
        return f"40 N External Push!{tag}", (255, 165, 60)
    if t < 2.0:
        return f"Standing (WBC){tag}", (220, 230, 240)
    if t < 3.0:
        return f"Trot in Place{tag}", (220, 230, 240)
    if t < 7.0:
        return f"Forward Walk  (vx = 0.5 m/s){tag}", (130, 230, 170)
    if t < 11.0:
        return f"Curved Left Turn  (vx = 0.3 m/s, wz = 0.5 rad/s){tag}", (130, 210, 255)
    if t < 14.0:
        return f"Lateral Side-Step  (vy = 0.2 m/s){tag}", (180, 190, 255)
    if 15.2 < t < 16.3:
        return f"Push Recovery{tag}", (255, 210, 120)
    if t < 17.0:
        return f"Trot in Place{tag}", (220, 230, 240)
    return f"Transition to Stand{tag}", (220, 230, 240)


def load_font(size: int):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def annotate(frame: np.ndarray, t: float, pushing: bool, speed: float, font) -> np.ndarray:
    img = Image.fromarray(frame).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    label, color = phase_label(t, pushing, speed)
    text = f"t = {t:4.1f} s  |  {label}"
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 12, 7
    draw.rounded_rectangle(
        [12, 12, 12 + tw + 2 * pad_x, 12 + th + 2 * pad_y],
        radius=6,
        fill=(15, 20, 28, 195),
    )
    draw.text((12 + pad_x, 12 + pad_y - 1), text, font=font, fill=color + (255,))
    return np.array(Image.alpha_composite(img, overlay).convert("RGB"))


def add_force_arrow(scene: mujoco.MjvScene, base_pos: np.ndarray, force: np.ndarray):
    mag = float(np.linalg.norm(force))
    if mag < 1e-6 or scene.ngeom >= scene.maxgeom:
        return
    u = force / mag
    length = np.clip(0.012 * mag, 0.30, 0.70)
    tip = base_pos - 0.14 * u + np.array([0.0, 0.0, 0.02])
    tail = tip - length * u
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_ARROW,
        np.zeros(3),
        np.zeros(3),
        np.eye(3).flatten(),
        np.array([1.0, 0.28, 0.06, 0.95], dtype=np.float32),
    )
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.022, tail, tip)
    scene.ngeom += 1


def load_pushes(cfg_path: Path):
    if not cfg_path.exists():
        return []
    cfg = yaml.safe_load(cfg_path.read_text()) or {}
    return [
        (float(p["start"]), float(p["duration"]), np.array(p["force"], dtype=float))
        for p in (cfg.get("pushes") or [])
    ]


def build_timeline(t_start: float, t_end: float, fps: int, speed: float, pushes, slow_push: bool):
    slow_windows = [(s - 0.10, s + dur + 0.85) for s, dur, _ in pushes] if slow_push else []
    times, speeds = [], []
    t = t_start
    while t < t_end:
        sp = 0.5 if any(a <= t <= b for a, b in slow_windows) else speed
        times.append(t)
        speeds.append(sp)
        t += sp / fps
    return times, speeds


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("qpos", nargs="?", default="logs/walk_qpos.csv")
    ap.add_argument("output", nargs="?", default="docs/demo.gif")
    ap.add_argument("--config", default="config/walk.yaml")
    ap.add_argument("--start", type=float, default=2.0)
    ap.add_argument("--end", type=float, default=17.5)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--speed", type=float, default=1.5)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=288)
    ap.add_argument("--distance", type=float, default=1.55)
    ap.add_argument("--azimuth", type=float, default=135.0)
    ap.add_argument("--elevation", type=float, default=-22.0)
    ap.add_argument("--no-slow-push", action="store_true")
    args = ap.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    data = np.loadtxt(args.qpos, delimiter=",")
    t_all, qpos_all = data[:, 0], data[:, 1:]
    pushes = load_pushes(Path(args.config))

    sample_times, frame_speeds = build_timeline(
        args.start, min(args.end, float(t_all[-1])), args.fps, args.speed, pushes, not args.no_slow_push
    )

    m = mujoco.MjModel.from_xml_path("models/scene.xml")
    d = mujoco.MjData(m)
    base_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    renderer = mujoco.Renderer(m, height=args.height, width=args.width)

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = base_id
    cam.distance = args.distance
    cam.azimuth = args.azimuth
    cam.elevation = args.elevation

    font = load_font(14 if args.width <= 520 else 15)
    frames = []
    for ts, sp in zip(sample_times, frame_speeds):
        idx = int(np.argmin(np.abs(t_all - ts)))
        t_cur = float(t_all[idx])
        d.qpos[:] = qpos_all[idx]
        mujoco.mj_forward(m, d)
        renderer.update_scene(d, camera=cam)

        f_total = np.zeros(3)
        for p_start, p_dur, f_vec in pushes:
            if p_start <= t_cur <= p_start + p_dur:
                f_total += f_vec
        pushing = float(np.linalg.norm(f_total)) > 1e-6
        if pushing:
            add_force_arrow(renderer.scene, d.xpos[base_id].copy(), f_total)

        frames.append(annotate(renderer.render(), t_cur, pushing, sp, font))

    renderer.close()

    if out_path.suffix.lower() == ".gif" and shutil.which("ffmpeg"):
        with tempfile.TemporaryDirectory() as tmp:
            raw_mp4 = Path(tmp) / "raw.mp4"
            palette = Path(tmp) / "palette.png"
            proc = subprocess.Popen(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-f", "rawvideo", "-vcodec", "rawvideo",
                    "-s", f"{args.width}x{args.height}", "-pix_fmt", "rgb24", "-r", str(args.fps),
                    "-i", "-", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
                    str(raw_mp4),
                ],
                stdin=subprocess.PIPE,
            )
            for fr in frames:
                proc.stdin.write(fr.tobytes())
            proc.stdin.close()
            proc.wait()
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_mp4),
                    "-vf", f"fps={args.fps},scale={args.width}:-1:flags=lanczos,palettegen=max_colors=80:stats_mode=diff",
                    str(palette),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_mp4), "-i", str(palette),
                    "-lavfi", f"fps={args.fps},scale={args.width}:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=none",
                    str(out_path),
                ],
                check=True,
            )
    else:
        pil_frames = [Image.fromarray(fr) for fr in frames]
        pil_frames[0].save(
            out_path, save_all=True, append_images=pil_frames[1:],
            duration=int(1000 / args.fps), loop=0, optimize=True,
        )

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"wrote {out_path} ({len(frames)} frames @ {args.fps} fps, {size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
