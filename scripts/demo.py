#!/usr/bin/env python3
"""Render one synthetic shot (or read your own video), run the full pipeline, draw the result.

    python scripts/demo.py --seed 0 --out results/demo           # synthetic
    python scripts/demo.py --video my_shot.mp4 --out results/me   # your own (fixed tripod) clip

Produces demo.png: (a) a frame with the tracked ball, the observed part of the
fitted arc and the PREDICTED remainder reprojected; (b) side view in metres with
the ground truth (synthetic only); (c) the rim plane with the predicted entry
point, its 1/2-sigma ellipses and the rim.
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hoopvision import constants as C  # noqa: E402
from hoopvision.pipeline import analyze_shot  # noqa: E402


def read_video(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    return frames, fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", default=None)
    ap.add_argument("--out", default="results/demo")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    gt = None
    if a.video:
        frames, fps = read_video(a.video)
        kps = None
    else:
        from hoopvision.data.render import render_shot
        from hoopvision.data.synthetic import ShooterProfile, sample_camera, sample_shot
        rng = np.random.default_rng(a.seed)
        gt = sample_shot(rng, ShooterProfile())
        cam_true = sample_camera(rng, shooter_pos=gt.shooter_pos)
        frames, g2 = render_shot(cam_true, gt, rng)
        fps = 60.0
        kps = g2["keypoints"] + rng.normal(0, 2, g2["keypoints"].shape)
    A = analyze_shot(frames, fps, kps)
    cam = A.calib.camera
    th = A.drag.theta if A.drag is not None else A.fit.theta
    # ---------------- (a) image overlay
    k_show = int(np.clip(np.searchsorted(A.times, A.cutoff_time), 0, len(frames) - 1))
    img = frames[k_show].copy()
    t_obs = np.linspace(A.fit.t_ref, A.cutoff_time, 60)
    t_pred = np.linspace(A.cutoff_time, A.fit.t_ref + (A.entry.tau if A.entry and A.entry.reaches_rim else 1.0), 40)
    pos = A.drag.position if A.drag is not None else A.fit.position
    for ts, col in ((t_obs, (0, 220, 0)), (t_pred, (0, 0, 255))):
        uv = cam.project(pos(ts))
        cv2.polylines(img, [np.round(uv).astype(np.int32)], False, col, 2, cv2.LINE_AA)
    for u in A.track_uv[np.isfinite(A.track_uv[:, 0])]:
        cv2.circle(img, tuple(np.round(u).astype(int)), 2, (255, 255, 0), -1)
    for p in cam.project(C.backboard_keypoints_world()):
        cv2.drawMarker(img, tuple(np.round(p).astype(int)), (255, 0, 255), cv2.MARKER_CROSS, 8, 1)
    txt = (f"P(make)={A.p_make:.2f}  entry {A.entry.angle_deg:.1f} deg, offset {100 * A.entry.offset:.1f} cm"
           if A.entry is not None and A.entry.reaches_rim else "short of the rim")
    cv2.putText(img, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(f"{a.out}/overlay.png", img)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Ellipse
    fig = plt.figure(figsize=(14, 4.6))
    ax0 = fig.add_subplot(1, 3, 1)
    ax0.imshow(img[..., ::-1])
    ax0.set_axis_off()
    ax0.set_title("tracked (cyan), fitted (green), predicted (red)")
    ax1 = fig.add_subplot(1, 3, 2)
    tt = np.linspace(A.fit.t_ref, A.fit.t_ref + (A.entry.tau if A.entry.reaches_rim else 1.2), 200)
    X = pos(tt)
    s = np.hypot(X[:, 0], X[:, 1])
    ax1.plot(s, X[:, 2], "r-", label="estimate")
    if gt is not None:
        G = gt.ball[gt.times >= 0]
        ax1.plot(np.hypot(G[:, 0], G[:, 1]), G[:, 2], "k--", lw=1, label="ground truth")
    ax1.plot([0 - C.RIM_RADIUS, C.RIM_RADIUS], [C.RIM_HEIGHT] * 2, color="orange", lw=4, label="rim")
    ax1.axvline(-C.RIM_CENTER_TO_BACKBOARD, color="gray", lw=3)
    ax1.set_xlabel("horizontal distance from rim centre (m)")
    ax1.set_ylabel("height (m)")
    ax1.set_aspect("equal")
    ax1.legend(fontsize=8)
    ax2 = fig.add_subplot(1, 3, 3)
    ax2.add_patch(Circle((0, 0), 100 * C.RIM_RADIUS, fill=False, color="orange", lw=3))
    ax2.add_patch(Circle((0, 0), 100 * (C.RIM_RADIUS - C.BALL_RADIUS), fill=False, color="orange", ls=":"))
    if A.entry is not None and A.entry.reaches_rim:
        from hoopvision.physics.drag_fit import entry_drag
        _, J = entry_drag(th)
        S = (J @ (A.drag.cov if A.drag is not None else A.fit.cov) @ J.T)[:2, :2] * 1e4
        w, V = np.linalg.eigh(S)
        ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
        for k in (1, 2):
            ax2.add_patch(Ellipse(100 * A.entry.point[:2], 2 * k * np.sqrt(w[1]), 2 * k * np.sqrt(w[0]), angle=ang,
                                  fill=False, color="r", alpha=0.8 / k))
        ax2.plot(*(100 * A.entry.point[:2]), "r+", ms=12)
    if gt is not None:
        from hoopvision.physics.drag_fit import entry_drag
        te, _ = entry_drag(np.r_[gt.release_point, gt.release_velocity])
        if te.reaches_rim:
            ax2.plot(*(100 * te.point[:2]), "kx", ms=10, label="true entry")
        ax2.set_title(f"rim plane (cm) - {'MADE' if gt.made else 'MISSED'} (truth)")
    ax2.set_xlim(-60, 60)
    ax2.set_ylim(-60, 60)
    ax2.set_aspect("equal")
    ax2.set_xlabel("x (cm)")
    ax2.set_ylabel("y (cm, toward court)")
    fig.tight_layout()
    fig.savefig(f"{a.out}/demo.png", dpi=130)
    print(txt, "| features:", {k: round(v, 3) for k, v in A.features.items()})


if __name__ == "__main__":
    main()
