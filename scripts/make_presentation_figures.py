#!/usr/bin/env python3
"""Presentation figures in one dark style (deck palette), written to presentation/figures/.

    python scripts/make_presentation_figures.py

Panels: hero frame with tracked ball + fitted/predicted arc; computer-vision breakdown
(edges + fitted board model, calibration overlay, motion-blurred ball alpha matte with
moment ellipse, rim-plane entry with uncertainty); Durant parabola vs drag; live P(make)
traces; Curry / Durant / Thompson rim-plane scatter.
"""
from __future__ import annotations

import gzip
import csv
import json
import os
import pickle
import sys
import warnings

import cv2
import numpy as np

warnings.filterwarnings("ignore")
ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import matplotlib  # noqa: E402
import matplotlib.colors  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Ellipse  # noqa: E402

from hoopvision import constants as C  # noqa: E402

THEME_NAME = os.environ.get("FIG_THEME", "dark")   # dark | paper (Grid deck) | report (white, for the CVPR report)
PAPER = THEME_NAME in ("paper", "report")
OUT = os.path.join(ROOT, "presentation", {"dark": "figures", "paper": "figures_paper", "report": "figures_report"}[THEME_NAME])
os.makedirs(OUT, exist_ok=True)

# deck palette ("paper" = cream + black ink + basketball orange, for the Grid deck)
if PAPER:
    BG, CARD, INK, MUTED, GRID = "#F0EBDE", "#F0EBDE", "#141414", "#5C574D", "#D6CFBC"
    ORANGE, TEAL, RED = "#E8590C", "#141414", "#9A9283"   # TEAL = "made / fitted", RED = "missed"
    if THEME_NAME == "report":
        BG, CARD, GRID = "#FFFFFF", "#FFFFFF", "#E3E3E3"
    AX2, MATTE = "#FFFFFF", matplotlib.colors.LinearSegmentedColormap.from_list("paper", [CARD, "#141414"])
    FONT, TITLE_FONT = ("DejaVu Sans", "DejaVu Sans") if THEME_NAME == "report" else ("JetBrains Mono", "Google Sans")
else:
    BG, CARD, INK, MUTED, GRID = "#111318", "#1B1F28", "#F4F5F7", "#9AA3B2", "#2A303C"
    ORANGE, TEAL, RED = "#F07A2A", "#34D1BF", "#E5484D"
    AX2, MATTE, FONT, TITLE_FONT = "#34D1BF", "magma", "DejaVu Sans", "DejaVu Sans"
OVL = "#F0EBDE" if PAPER else TEAL  # overlay colour on rendered frames
BGR = lambda h: tuple(int(h[i:i + 2], 16) for i in (5, 3, 1))  # noqa: E731

plt.rcParams.update({"font.family": FONT, "font.size": 13, "axes.edgecolor": INK if PAPER else GRID,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.facecolor": CARD, "figure.facecolor": CARD, "savefig.facecolor": CARD,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=220, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("wrote", name)


# ------------------------------------------------------------------ synthetic shot + CV
def synthetic_panels():
    from hoopvision.data.render import render_shot
    from hoopvision.data.synthetic import ShooterProfile, sample_camera, sample_shot
    from hoopvision.pipeline import analyze_shot
    from hoopvision.physics.drag_fit import entry_drag
    from hoopvision.calib_tools import draw_calibration_qa
    from hoopvision.vision.backboard import detect_backboard
    from hoopvision.vision.canny import canny
    from hoopvision.vision.ball_detector import alpha_matte, blob_moments, shape_from_moments

    for seed in (0, 1, 5, 3):
        rng = np.random.default_rng(seed)
        gt = sample_shot(rng, ShooterProfile())
        cam_t = sample_camera(rng, shooter_pos=gt.shooter_pos)
        frames, g2 = render_shot(cam_t, gt, rng)
        kps = g2["keypoints"] + rng.normal(0, 2, g2["keypoints"].shape)
        try:
            A = analyze_shot(frames, 60.0, kps, rng=rng)
        except Exception as ex:  # noqa: BLE001
            print("seed", seed, "failed", ex)
            continue
        if A.drag is not None and A.entry is not None and A.entry.reaches_rim:
            break
    cam = A.calib.camera
    te, _ = entry_drag(np.r_[gt.release_point, gt.release_velocity])
    meta = {"seed": seed, "made": bool(gt.made), "p_make": float(A.p_make), "entry_angle": float(A.entry.angle_deg),
            "true_entry_angle": float(te.angle_deg),
            "entry_err_cm": float(100 * np.linalg.norm(A.entry.point[:2] - te.point[:2])),
            "release_speed": A.features.get("release_speed"), "release_angle": A.features.get("release_angle"),
            "cutoff_before_rim_s": float(A.fit.t_ref + A.entry.tau - A.cutoff_time) if A.drag is None else
            float(A.drag.t_ref + A.entry.tau - A.cutoff_time)}
    json.dump(meta, open(os.path.join(OUT, "hero_meta.json"), "w"), indent=1)

    # hero: frame near the cutoff with the arc
    t_ref = A.drag.t_ref
    k_show = int(np.clip(np.searchsorted(A.times, A.cutoff_time) + 4, 0, len(frames) - 1))
    img = frames[k_show].copy()
    ss = 4
    big = cv2.resize(img, None, fx=ss, fy=ss, interpolation=cv2.INTER_CUBIC)

    def poly(uv, col, th, dashed=False):
        p = np.round(uv * ss * 16).astype(np.int32)
        if not dashed:
            cv2.polylines(big, [p], False, col, th, cv2.LINE_AA, shift=4)
        else:
            for i in range(0, len(p) - 1, 2):
                cv2.line(big, tuple(p[i]), tuple(p[i + 1]), col, th, cv2.LINE_AA, shift=4)

    t_obs = np.linspace(t_ref, A.cutoff_time, 80)
    t_pred = np.linspace(A.cutoff_time, t_ref + A.entry.tau, 40)
    poly(cam.project(A.drag.position(t_obs)), BGR(OVL), 10)
    poly(cam.project(A.drag.position(t_pred)), BGR(ORANGE), 10, dashed=True)
    rim = C.rim_points_world(120)
    poly(np.vstack([cam.project(rim), cam.project(rim[:1])]), BGR(ORANGE), 6)
    for u in A.track_uv[np.isfinite(A.track_uv[:, 0])][::2]:
        cv2.circle(big, tuple(np.round(u * ss * 16).astype(int)), 7 * 16, (255, 255, 255), -1, cv2.LINE_AA, 4)
    for p in cam.project(C.backboard_keypoints_world()):
        cv2.circle(big, tuple(np.round(p * ss * 16).astype(int)), 11 * 16, BGR(OVL), 4, cv2.LINE_AA, 4)
    cv2.imwrite(os.path.join(OUT, "hero.png"), big)
    # tighter crop around the action for the title slide
    allp = np.vstack([cam.project(A.drag.position(np.r_[t_obs, t_pred])), cam.project(C.backboard_points_world())])
    x0, y0 = np.maximum(allp.min(0) - [90, 70], 0)
    x1, y1 = np.minimum(allp.max(0) + [90, 260], [img.shape[1], img.shape[0]])
    cv2.imwrite(os.path.join(OUT, "hero_crop.png"), big[int(y0 * ss):int(y1 * ss), int(x0 * ss):int(x1 * ss)])

    # (a) edges + fitted board model
    bg = np.median(np.stack(frames[::3]), axis=0).astype(np.uint8)
    kp, dbg = detect_backboard(bg, return_debug=True)
    bb = cam.project(C.backboard_points_world())
    bx0, by0 = np.floor(bb.min(0) - 25).astype(int)
    bx1, by1 = np.ceil(bb.max(0) + 25).astype(int)
    gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
    E = canny(gray, sigma=1.0)
    crop = np.zeros((by1 - by0, bx1 - bx0, 3), np.uint8)
    crop[:] = BGR(CARD)
    crop[E[by0:by1, bx0:bx1]] = BGR(MUTED)
    s2 = 6
    crop = cv2.resize(crop, None, fx=s2, fy=s2, interpolation=cv2.INTER_NEAREST)
    pts = C.backboard_points_world()
    for q in (pts[:4], pts[4:]):
        uv = (cam.project(q) - [bx0, by0]) * s2
        cv2.polylines(crop, [np.round(np.vstack([uv, uv[:1]]) * 16).astype(np.int32)], False, BGR(TEAL), 4, cv2.LINE_AA, 4)
    for p in (kp - [bx0, by0]) * s2:
        cv2.circle(crop, tuple(np.round(p * 16).astype(int)), 9 * 16, BGR(ORANGE), -1, cv2.LINE_AA, 4)
    cv2.imwrite(os.path.join(OUT, "cv_edges.png"), crop)

    # (b) calibration overlay
    qa = draw_calibration_qa(bg, cam)[40:]  # drop the text banner
    cv2.imwrite(os.path.join(OUT, "cv_calibration.png"), cv2.resize(qa, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC))

    # (c) motion-blurred ball: raw crop + alpha matte + moment ellipse
    speeds = np.linalg.norm(np.gradient(g2["ball_uv"], axis=0), axis=1)
    cand = [k for k in range(len(frames)) if gt.times[k] > 0.05 and np.isfinite(A.track_uv[k, 0])]
    k = max(cand, key=lambda q: speeds[q] / max(g2["ball_diam"][q], 1))
    u = A.track_uv[k]
    r = int(max(g2["ball_diam"][k] * 1.4, 18))
    cx, cy = int(u[0]), int(u[1])
    patch = frames[k][cy - r:cy + r, cx - r:cx + r]
    bpatch = bg[cy - r:cy + r, cx - r:cx + r]
    core = patch.reshape(-1, 3)[np.argsort(-cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[..., 1].ravel())[:15]]
    alpha = alpha_matte(patch, bpatch, np.median(core, axis=0))
    alpha[alpha < 0.08] = 0
    _, c, S = blob_moments(alpha > 0, weights=alpha)
    d, L, ang = shape_from_moments(S)
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.1), gridspec_kw={"wspace": 0.06})
    axs[0].imshow(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB), interpolation="lanczos")
    axs[1].imshow(alpha, cmap=MATTE, interpolation="lanczos", vmin=0, vmax=1)
    w, V = np.linalg.eigh(S)
    for kk, col in ((0, AX2), (1, ORANGE)):
        v = V[:, kk] * 2 * np.sqrt(max(w[kk], 1e-9))
        axs[1].plot([c[0] - v[0], c[0] + v[0]], [c[1] - v[1], c[1] + v[1]], color=col, lw=2.5)
    for a in axs:
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for s in a.spines.values():
            s.set_visible(False)
    save(fig, "cv_ball_blur.png")
    meta.update({"blur_frame": int(k), "d_est": float(d), "d_true": float(g2["ball_diam"][k]), "blur_px": float(L)})
    json.dump(meta, open(os.path.join(OUT, "hero_meta.json"), "w"), indent=1)

    # (d) rim plane: predicted entry with 1/2-sigma ellipses vs truth
    ent, J = entry_drag(A.drag.theta)
    Sxy = (J @ A.drag.cov @ J.T)[:2, :2] * 1e4
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.add_patch(Circle((0, 0), 100 * C.RIM_RADIUS, fill=False, color=ORANGE, lw=4))
    ax.add_patch(Circle((0, 0), 100 * (C.RIM_RADIUS - C.BALL_RADIUS), fill=False, color=ORANGE, lw=1.2, ls=":"))
    w, V = np.linalg.eigh(Sxy)
    angd = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
    for kk, al in ((1, 0.35), (2, 0.15)):
        ax.add_patch(Ellipse(100 * ent.point[:2], 2 * kk * np.sqrt(w[1]), 2 * kk * np.sqrt(w[0]), angle=angd,
                             color=TEAL, alpha=al, lw=0))
    ax.plot(*(100 * ent.point[:2]), "+", color=TEAL, ms=16, mew=3, label="predicted 0.2 s early")
    ax.plot(*(100 * te.point[:2]), "x", color=INK, ms=12, mew=3, label="true entry")
    ax.set_xlim(-45, 45); ax.set_ylim(-45, 45); ax.set_aspect("equal")
    ax.set_xlabel("x (cm)"); ax.set_ylabel("y (cm)")
    ax.legend(loc="lower left", fontsize=10, frameon=False, labelcolor=INK)
    save(fig, "cv_rim_plane.png")
    return meta


# ------------------------------------------------------------------ Durant parabola vs drag
def durant_panels():
    R = [r for r in json.load(open(os.path.join(ROOT, "results/durant/shots.json")))
         if r.get("tracked") and r["chart_dist_ft"] >= 8 and "drag_depth_err_ft" in r]
    y = np.array([r["made"] for r in R])
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 4.6), sharey=True)
    for ax, (dk, lk, ttl) in zip(axs, (("depth_err_ft", "lateral_err_ft", "drag-free parabola"),
                                      ("drag_depth_err_ft", "drag_lateral_err_ft", "with air drag (ours)"))):
        de, le = 12 * np.array([r[dk] for r in R]), 12 * np.array([r[lk] for r in R])
        ax.add_patch(Circle((0, 0), 9, fill=False, color=ORANGE, lw=3.5))
        ax.scatter(le[y == 0], de[y == 0], s=16, c=RED, marker="x", lw=1.2, alpha=0.8, label="missed")
        ax.scatter(le[y == 1], de[y == 1], s=16, c=TEAL, alpha=0.85, label="made")
        ax.axhline(de[y == 1].mean(), color=INK, lw=1.2, ls="--")
        ax.set_title(f"{ttl}\nmakes centre {de[y == 1].mean():+.1f} in", color=INK, fontsize=13, fontfamily=TITLE_FONT)
        ax.set_xlim(-20, 20); ax.set_ylim(-20, 20); ax.set_aspect("equal")
        ax.set_xlabel("left / right (in)")
    axs[0].set_ylabel("short / long (in)")
    axs[1].legend(loc="lower right", fontsize=10, frameon=False, labelcolor=INK)
    save(fig, "durant_drag.png")


# ------------------------------------------------------------------ live traces
def live_panels():
    import live_analysis as LA
    streams, _ = pickle.load(open(os.path.join(ROOT, "results/live/stream_records.pkl"), "rb"))
    recs = streams["durant"]
    LA.analyse(recs, 20, 0, "durant", lambda s: None)
    good = [r for r in recs if np.isfinite(r["p_cal"]).sum() > 15]
    made = [r for r in good if r["made"]]
    miss = [r for r in good if not r["made"]]

    def score(r, target):  # clear, monotone-ish examples
        p = r["p_cal"][np.isfinite(r["p_cal"])]
        return abs(p[-1] - target) + 0.3 * abs(p[0] - 0.5)
    m = sorted(made, key=lambda r: score(r, 1))[2]
    x = sorted(miss, key=lambda r: score(r, 0))[2]
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    ax.axhspan(0.9, 1.0, color=TEAL, alpha=0.08, lw=0)
    ax.axhspan(0.0, 0.1, color=RED, alpha=0.08, lw=0)
    for r, col, lab in ((m, TEAL, "made"), (x, RED, "missed")):
        ok = np.isfinite(r["p_cal"])
        ax.plot(r["t"][ok] - r["t_rim"], r["p_cal"][ok], color=col, lw=3.2, label=f"Durant shot ({lab})")
    ax.set_ylim(-0.02, 1.02); ax.set_xlim(-1.0, 0.02)
    ax.set_xlabel("seconds before the ball reaches the rim"); ax.set_ylabel("live P(make)")
    ax.legend(loc="upper left", fontsize=10.5, frameon=False, labelcolor=INK)
    save(fig, "live_traces.png")


# ------------------------------------------------------------------ league stars
def league_panels():
    rows = [r for r in csv.DictReader(gzip.open(os.path.join(ROOT, "results/league/shots.csv.gz"), "rt"))
            if r["tracked"] == "True" and r["drag_depth_err_ft"] not in ("", "nan")
            and float(r["chart_dist_ft"]) >= 8 and abs(float(r["drag_depth_err_ft"])) < 3]
    stars = [("201939", "Stephen Curry"), ("201142", "Kevin Durant"), ("202691", "Klay Thompson")]
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.5), sharey=True, gridspec_kw={"wspace": 0.18})
    for ax, (pid, nm) in zip(axs, stars):
        P = [r for r in rows if r["player_id"] == pid]
        y = np.array([int(r["made"]) for r in P])
        de = 12 * np.array([float(r["drag_depth_err_ft"]) for r in P])
        le = 12 * np.array([float(r["drag_lateral_err_ft"]) for r in P])
        ax.add_patch(Circle((0, 0), 9, fill=False, color=ORANGE, lw=3.5))
        ax.scatter(le[y == 0], de[y == 0], s=12, c=RED, marker="x", lw=1, alpha=0.75)
        ax.scatter(le[y == 1], de[y == 1], s=12, c=TEAL, alpha=0.8)
        ax.add_patch(Ellipse((le.mean(), de.mean()), 2 * le.std(), 2 * de.std(), fill=False, color=INK, lw=1.6, ls="--"))
        ax.set_title(f"{nm}", color=INK, fontsize=15, pad=64, fontfamily=TITLE_FONT)
        ax.text(0.5, 1.02, f"{len(P)} shots\nshort/long ±{de.std():.1f} in\nleft/right ±{le.std():.1f} in",
                transform=ax.transAxes, ha="center", va="bottom", color=MUTED, fontsize=10, linespacing=1.3)
        ax.set_xlim(-22, 22); ax.set_ylim(-22, 22); ax.set_aspect("equal")
        ax.set_xlabel("left / right (in)")
    axs[0].set_ylabel("short / long (in)")
    save(fig, "league_stars.png")


if __name__ == "__main__":
    which = sys.argv[1:] or ["synthetic", "durant", "live", "league"]
    if "durant" in which:
        durant_panels()
    if "live" in which:
        live_panels()
    if "league" in which:
        league_panels()
    if "synthetic" in which:
        print(synthetic_panels())
