#!/usr/bin/env python3
"""Render docs/srbd_explainer.gif (+ static PNG) explaining the single-rigid-body model.

Deps: matplotlib, Pillow, numpy.
Usage: python scripts/make_srbd_gif.py [--out docs] [--samples DIR]
"""
import argparse
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon
from PIL import Image

W, H, FPS, DUR = 960, 540, 20, 12
N = FPS * DUR
BG, TEAL, WHITE, ORANGE = "#0d1b2e", "#2dd4bf", "#ffffff", "#fb923c"
NEAR, FARC = "#d5dee9", "#7b8da3"
TRUNK, TRUNK_BACK = "#16345a", "#0f2744"
BOXFILL = "#13294a"
FS = 14.5  # pt at 100 dpi == ~20 px

# ---- robot geometry (world px at scale 1) ----
CX0, CY0 = 330.0, 268.0
TW, TH, TR = 300.0, 64.0, 22.0
HIP_DX, HIP_DY = 110.0, 30.0
FAR_OFF = (40.0, -14.0)
GN, GF = 432.0, 420.0          # near / far ground lines
THIGH = CALF = 72.0
TOTAL_F = 150.0                # total force-arrow length (== gravity arrow length)

# order: f1..f4 = FL, FR, RL, RR  (trot pairs: FL+RR and FR+RL)
FEET = [("FL", 0, +1), ("FR", 1, +1), ("RL", 0, -1), ("RR", 1, -1)]
MIDS = {"FR": [6.375, 7.875], "RL": [6.375, 7.875],
        "FL": [7.125, 8.625], "RR": [7.125, 8.625]}

fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
ax = fig.add_axes([0, 0, 1, 1])


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def win(t, a, b, fi=0.3, fo=0.3):
    return smooth((t - a) / fi) * (1 - smooth((t - (b - fo)) / fo))


def contact(name, t):
    """returns (c, s): c = force weight 0..1, s = swing progress 0..1 or None"""
    d, m = min((abs(t - m), m) for m in MIDS[name])
    c = smooth((d - 0.275) / 0.1)
    s = (t - (m - 0.275)) / 0.55 if d < 0.275 else None
    return c, s


def rot(p, piv, ang):
    ca, sa = math.cos(ang), math.sin(ang)
    x, y = p[0] - piv[0], p[1] - piv[1]
    return (piv[0] + ca * x - sa * y, piv[1] + sa * x + ca * y)


def rrect(cx, cy, w, h, r, n=8):
    pts = []
    for (ccx, ccy, a0) in [(cx + w / 2 - r, cy - h / 2 + r, -90), (cx + w / 2 - r, cy + h / 2 - r, 0),
                           (cx - w / 2 + r, cy + h / 2 - r, 90), (cx - w / 2 + r, cy - h / 2 + r, 180)]:
        for k in range(n + 1):
            a = math.radians(a0 + 90 * k / n)
            pts.append((ccx + r * math.cos(a), ccy + r * math.sin(a)))
    return pts


def knee(h, f):
    dx, dy = f[0] - h[0], f[1] - h[1]
    d = min(max(math.hypot(dx, dy), 1.0), THIGH + CALF - 0.5)
    ang = math.atan2(dy, dx)
    A = math.acos(max(-1, min(1, (THIGH ** 2 + d ** 2 - CALF ** 2) / (2 * THIGH * d))))
    k1 = (h[0] + THIGH * math.cos(ang + A), h[1] + THIGH * math.sin(ang + A))
    k2 = (h[0] + THIGH * math.cos(ang - A), h[1] + THIGH * math.sin(ang - A))
    return k1 if k1[0] < k2[0] else k2  # knees point backwards


def render(t):
    ax.cla()
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    # ---------- camera / scene-4 shrink ----------
    q = smooth((t - 9.0) / 0.8) * (1 - smooth((t - 11.3) / 0.6))
    s = 1.2 * (1 - 0.5 * q)
    REF, TGT = (CX0, 340.0), (190.0, 290.0)
    A = (REF[0] + q * (TGT[0] - REF[0]), REF[1] + q * (TGT[1] - REF[1]))

    def P(x, y):
        return (A[0] + s * (x - REF[0]), A[1] + s * (y - REF[1]))

    def txt(x, y, string, color=WHITE, ha="center", va="center", alpha=1.0, halo=False, z=20):
        if alpha < 0.02:
            return
        tt = ax.text(x, y, string, color=color, ha=ha, va=va, fontsize=FS, alpha=alpha,
                     zorder=z, linespacing=1.25)
        if halo:
            tt.set_path_effects([pe.withStroke(linewidth=3.5, foreground=BG)])

    def line(pts, color, lw, alpha=1.0, ls="-", z=3, cap="round"):
        if alpha < 0.02:
            return
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=color, lw=lw, alpha=alpha, ls=ls, zorder=z,
                solid_capstyle=cap, dash_capstyle="round")

    def arrow(a, b, color, lw, alpha=1.0, ms=18, z=12):
        if alpha < 0.02:
            return
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms, lw=lw,
                                     color=color, alpha=alpha, shrinkA=0, shrinkB=0, zorder=z))

    # ---------- phase signals ----------
    dash = smooth((t - 0.5) / 1.0) * (1 - smooth((t - 9.0) / 0.6))
    w3 = win(t, 6.0, 9.0)
    bob = 2.0 * math.sin(2 * math.pi * t / 1.5) * w3
    tilt = math.radians(0.8) * math.sin(2 * math.pi * t / 1.5 + 1.0) * w3
    cy = CY0 + bob
    piv = (CX0, cy)
    fade9 = 1 - smooth((t - 9.0) / 0.4)
    g_force = smooth((t - 3.2) / 0.9) * fade9
    g_grav = smooth((t - 3.6) / 0.7) * fade9
    a_lever = smooth((t - 4.0) / 0.7) * fade9
    a_eq = smooth((t - 4.6) / 0.6) * fade9

    # ---------- ground ----------
    gx0, gx1 = CX0 - 250, CX0 + 250
    line([P(gx0 + 30, GF), P(gx1 - 30, GF)], "#2b4566", 1.6 * s, z=0)
    line([P(gx0, GN), P(gx1, GN)], "#9fb3c8", 2.6 * s, z=0)
    x = gx0 + 6
    while x < gx1:
        line([P(x, GN + 2), P(x - 11, GN + 14)], "#4d6684", 1.6 * s, z=0)
        x += 22

    # ---------- trunk ----------
    front = [rot(p, piv, tilt) for p in rrect(CX0, cy, TW, TH, TR)]
    back = [rot(p, piv, tilt) for p in rrect(CX0 + FAR_OFF[0], cy + FAR_OFF[1], TW, TH, TR)]
    ax.add_patch(Polygon([P(*p) for p in back], closed=True, fc=TRUNK_BACK, ec="#1f6f73",
                         lw=2 * s, zorder=1, joinstyle="round"))
    for (lx, ly) in [(-TW / 2 + TR, -TH / 2), (TW / 2 - TR, -TH / 2), (TW / 2 - TR, TH / 2)]:
        a0 = rot((CX0 + lx, cy + ly), piv, tilt)
        b0 = rot((CX0 + lx + FAR_OFF[0], cy + ly + FAR_OFF[1]), piv, tilt)
        line([P(*a0), P(*b0)], "#1f6f73", 1.8 * s, z=1)
    ax.add_patch(Polygon([P(*p) for p in front], closed=True, fc=TRUNK, ec=TEAL,
                         lw=2.8 * s, zorder=3, joinstyle="round"))

    # ---------- legs, feet ----------
    feet = {}
    for name, far, sd in FEET:
        off = FAR_OFF if far else (0.0, 0.0)
        hip = rot((CX0 + sd * HIP_DX + off[0], cy + HIP_DY + off[1]), piv, tilt)
        gy = GF if far else GN
        fx, fy = CX0 + sd * HIP_DX + off[0], gy
        c, sw = contact(name, t)
        if sw is not None:
            fy -= 30 * math.sin(math.pi * sw)
            fx += 10 * math.sin(math.pi * sw)
        feet[name] = dict(hip=hip, foot=(fx, fy), c=c, far=far, sd=sd, gy=gy)
    for name, far, sd in FEET:
        F = feet[name]
        k = knee(F["hip"], F["foot"])
        col = FARC if far else NEAR
        z = 2 if far else 5
        pts = [P(*F["hip"]), P(*k), P(*F["foot"])]
        line(pts, col, 7.5 * s, alpha=1 - dash, z=z)
        line(pts, col, 2.0, alpha=dash, ls=(0, (3, 3)), z=z, cap="butt")
        r = (5.5 if far else 7.5) * s
        px, py = P(*F["foot"])
        ax.add_patch(Circle((px, py - r * 0.2), r, fc=col, ec=BG, lw=1.2, zorder=z + 0.1))

    # ---------- CoM ----------
    com = P(CX0, cy)
    ax.add_patch(Circle(com, 7.5 * max(s, 0.7), fc=TEAL, ec=WHITE, lw=1.4, zorder=14))
    txt(com[0] + 14, com[1] - 1, "CoM", ha="left", z=15)

    # ---------- scene 1 label ----------
    top = P(CX0, cy - TH / 2 - 42)
    txt(top[0], top[1], "one rigid body (mass m, inertia I)", alpha=win(t, 0.9, 6.2, 0.5, 0.5))

    # ---------- scene 2/3: forces ----------
    csum = sum(feet[n]["c"] for n, _, _ in FEET)
    flab = {"FL": "f₁", "FR": "f₂", "RL": "f₃", "RR": "f₄"}
    for name, far, sd in FEET:
        F = feet[name]
        L = TOTAL_F * F["c"] / csum * g_force
        fx, fy = F["foot"]
        ax_x = fx + sd * 14
        if L > 3 and F["c"] > 0.02:
            arrow(P(ax_x, fy - 10), P(ax_x, fy - 10 - L), TEAL, 3.6 * s, ms=17)
            if F["c"] > 0.5:
                lx, ly = P(ax_x, fy - 10 - L - 15)
                txt(lx, ly, flab[name], alpha=g_force, halo=True, z=18)
        # lever arm to the foot contact point
        alpha_l = a_lever * (F["c"] ** 1.5)
        if alpha_l > 0.02:
            cxp = P(CX0, cy)
            fp = P(fx, fy)
            line([cxp, fp], WHITE, 1.6, alpha=0.5 * alpha_l, ls=(0, (4, 4)), z=4, cap="butt")
            fr = 0.45
            lx, ly = cxp[0] + fr * (fp[0] - cxp[0]), cxp[1] + fr * (fp[1] - cxp[1])
            lx += {"FL": -16, "FR": 16, "RL": -16, "RR": 16}[name]
            txt(lx, ly, "r" + "₁₂₃₄"[[n for n, _, _ in FEET].index(name)],
                ha="center", alpha=alpha_l, halo=True, z=17)

    # gravity
    if g_grav > 0.02:
        Lg = TOTAL_F * g_grav
        arrow(P(CX0, cy + 8), P(CX0, cy + 8 + Lg), ORANGE, 3.6 * s, ms=17)
        gp = P(CX0 + 12, cy + 8 + Lg * 0.75)
        txt(gp[0], gp[1], "m·g", color=ORANGE, ha="left", alpha=g_grav, halo=True, z=18)

    # equations
    txt(940, 48, "Σ fᵢ − m·g = m·a", ha="right", alpha=a_eq)
    txt(940, 92, "Σ rᵢ × fᵢ = I·α + ω × (I·ω)", ha="right", alpha=a_eq)

    # ---------- scene 3: swing labels + friction pyramid ----------
    for name, far, sd in FEET:
        F = feet[name]
        al = 1 - F["c"]
        if al > 0.02:
            gx = CX0 + sd * (HIP_DX + 30) + (FAR_OFF[0] if sd > 0 else 0)
            tx = gx if sd > 0 else CX0 - HIP_DX - 30
            px, py = P(tx, 398)
            txt(px, py, "swing: f = 0", ha="left" if sd > 0 else "right", alpha=al, halo=True, z=18)
    a_w = smooth((t - 6.2) / 0.4) * (1 - smooth((t - 8.7) / 0.3))
    cfl = feet["FL"]["c"]
    a_wedge = a_w * (0.25 + 0.75 * cfl)
    if a_wedge > 0.02:
        ax_, ay_ = feet["FL"]["foot"][0], GN - 3
        hgt, half = 74.0, 74.0 * 0.6
        ax.add_patch(Polygon([P(ax_, ay_), P(ax_ - half, ay_ - hgt), P(ax_ + half, ay_ - hgt)],
                             closed=True, fc=TEAL, ec=TEAL, lw=2, alpha=0.22 * a_wedge, zorder=6))
        line([P(ax_ - half, ay_ - hgt), P(ax_, ay_), P(ax_ + half, ay_ - hgt)], TEAL, 2.2, alpha=a_wedge, z=7)
        line([(632, 318), P(ax_ + half * 0.55, ay_ - hgt * 0.6)], TEAL, 1.5, alpha=0.8 * a_wedge, z=7)
    txt(640, 300, "friction pyramid μ = 0.6", ha="left", alpha=a_wedge, color=TEAL)
    txt(640, 334, "push only: fz ≥ 0", ha="left", alpha=a_wedge, color=TEAL)

    # ---------- scene 4: controllers ----------
    fl = 1 - smooth((t - 11.4) / 0.5)
    bx, bw, bh, gap, y0 = 430.0, 410.0, 68.0, 34.0, 28.0
    labels = ["Velocity command",
              "SRBD MPC 100 Hz —\noptimal foot forces f*",
              "Whole-Body QP 1 kHz —\njoint torques τ",
              "MuJoCo / robot"]
    al_b = []
    for i, lab in enumerate(labels):
        a = smooth((t - (9.3 + 0.25 * i)) / 0.3) * fl
        al_b.append(a)
        if a > 0.02:
            y = y0 + i * (bh + gap)
            ax.add_patch(FancyBboxPatch((bx, y), bw, bh, boxstyle="round,pad=0,rounding_size=12",
                                        fc=BOXFILL, ec=TEAL, lw=2.2, alpha=a, zorder=10))
            txt(bx + bw / 2, y + bh / 2, lab, alpha=a)
    for i in range(3):
        a = min(al_b[i], al_b[i + 1])
        ya = y0 + i * (bh + gap) + bh
        arrow((bx + bw / 2, ya + 2), (bx + bw / 2, ya + gap - 2), TEAL, 2.6, alpha=a, ms=16)
    a_state = smooth((t - 10.1) / 0.3) * fl
    if a_state > 0.02:
        xv = bx + bw + 38
        y3, y2, y1 = (y0 + 3 * (bh + gap) + bh / 2, y0 + 2 * (bh + gap) + bh / 2,
                      y0 + 1 * (bh + gap) + bh / 2)
        line([(bx + bw, y3), (xv, y3), (xv, y1)], "#cbd5e1", 1.8, alpha=a_state, z=9, cap="butt")
        arrow((xv, y2), (bx + bw + 2, y2), "#cbd5e1", 1.8, alpha=a_state, ms=14, z=9)
        arrow((xv, y1), (bx + bw + 2, y1), "#cbd5e1", 1.8, alpha=a_state, ms=14, z=9)
        txt(xv + 10, (y2 + y3) / 2, "state", ha="left", alpha=a_state, color="#cbd5e1")

    # ---------- captions ----------
    caps = [
        (0.4, 3.0, 0.4, 0.3, "SRBD: lump the robot into one rigid trunk,\nlegs are massless"),
        (3.0, 6.0, 0.3, 0.3, "Each foot pushes with force fᵢ — sum of forces moves\nthe CoM, moments rotate the body"),
        (6.0, 9.0, 0.3, 0.3, "Gait fixes which feet may push —\nthat keeps the MPC a convex QP"),
        (9.0, 11.6, 0.3, 0.3, "MPC plans forces on the simple model; WBC makes them\nphysically possible on the full model"),
    ]
    for a, b, fi, fo, s_ in caps:
        txt(W / 2, 503, s_, alpha=win(t, a, b, fi, fo), z=30)

    fig.canvas.draw()
    arr = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    return Image.fromarray(arr.copy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs")
    ap.add_argument("--samples", default=None)
    ap.add_argument("--colors", type=int, default=128)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    frames = [render(i / FPS) for i in range(N)]

    # static fallback: mid-animation frame (t = 4.5 s)
    render(4.5).save(os.path.join(args.out, "srbd_explainer.png"))

    if args.samples:
        os.makedirs(args.samples, exist_ok=True)
        for tt in (1.5, 4.5, 10.5):
            render(tt).save(os.path.join(args.samples, f"frame_{tt:.1f}s.png"))
        # seamless-loop check: frame at t=12 s must equal frame at t=0
        d = np.abs(np.asarray(render(12.0), dtype=int) - np.asarray(frames[0], dtype=int)).max()
        print("loop check: max pixel diff between t=12.0 and t=0 =", d)

    # shared palette from a montage of sampled frames (no dithering keeps text crisp)
    sel = frames[::12]
    sheet = Image.new("RGB", (W, H * len(sel)))
    for k, f in enumerate(sel):
        sheet.paste(f, (0, k * H))
    pal = sheet.quantize(colors=args.colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    path = os.path.join(args.out, "srbd_explainer.gif")
    q[0].save(path, save_all=True, append_images=q[1:], duration=int(1000 / FPS), loop=0, optimize=False)
    print(path, os.path.getsize(path) / 1e6, "MB")


if __name__ == "__main__":
    main()
