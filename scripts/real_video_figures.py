#!/usr/bin/env python
r"""Presentation figures for the real-video results.

    python scripts/real_video_figures.py --pkl results/real_video/shots_W170_pose.pkl --clips-dir CLIPS \
        --bg-dir BG --calib-dir results/real_video/calib --out results/real_video/figures --best A1:4,B:3,C:1

Figures
  shot_<clip>_<n>.png   frame with the ball trail, fitted arc (observed part / predicted part), backboard
                        keypoints + rim ellipse, metrics box
  strip_<clip>_<n>.png  detections over time (crops around the ball, every k-th frame)
  side_view.png         recovered metric arcs, distance-to-rim vs height, coloured by the true outcome
  calibration_qa.png    the four calibrated views with the fitted board layout, rim and 1 m floor grid
  live_<clip>_<n>.gif   the arc being predicted live, frame by frame
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import warnings

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from hoopvision import constants as C  # noqa: E402
from hoopvision.physics.release import propagate_drag  # noqa: E402
from hoopvision.realvideo.calib import WHITE_FRACS, layout_world  # noqa: E402

SC = 2  # drawing scale
COL_OBS = (60, 220, 60)      # BGR green: fitted arc over the observed (pre-cutoff) frames
COL_PRED = (0, 165, 255)     # orange: predicted continuation (after the cutoff, to the rim)
COL_POST = (255, 200, 0)     # cyan-ish: full post-hoc arc (thin)
COL_DET = (255, 255, 255)
COL_RIM = (0, 80, 255)


def read_frame(path, k):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(k))
    ok, f = cap.read()
    return f


def up(img):
    return cv2.resize(img, None, fx=SC, fy=SC, interpolation=cv2.INTER_CUBIC)


def P(uv):
    return np.round((np.asarray(uv, float) + 0.5) * SC - 0.5).astype(np.int32)


def poly(img, uv, col, th, dashed=False):
    uv = np.asarray(uv, float)
    uv = uv[np.all(np.isfinite(uv), 1)]
    if len(uv) < 2:
        return
    if not dashed:
        cv2.polylines(img, [P(uv)], False, col, th, cv2.LINE_AA)
        return
    seg = np.cumsum(np.r_[0, np.linalg.norm(np.diff(uv, axis=0), axis=1)])
    for i in range(len(uv) - 1):
        if int(seg[i] / 8) % 2 == 0:
            cv2.line(img, tuple(P(uv[i])), tuple(P(uv[i + 1])), col, th, cv2.LINE_AA)


def draw_board(img, cam, layout, fracs):
    W, Hh, zt = layout["W"], layout["Hh"], layout["ztop"]
    for fr in (WHITE_FRACS, fracs[4:8]):
        X = layout_world(W, Hh, zt, fr)
        uv = cam.project(np.vstack([X, X[:1]]))
        poly(img, uv, (255, 255, 0), 1)
        for p in uv[:4]:
            cv2.circle(img, tuple(P(p)), 3, (255, 0, 255), -1, cv2.LINE_AA)
    poly(img, cam.project(C.rim_points_world(96)[list(range(96)) + [0]]), COL_RIM, 2)


def text_box(img, lines, org=(14, 14), scale=0.62, pad=8):
    fh = int(26 * scale / 0.62)
    w = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] for t, _ in lines) + 2 * pad
    h = fh * len(lines) + 2 * pad
    x0, y0 = org
    ov = img.copy()
    cv2.rectangle(ov, (x0, y0), (x0 + w, y0 + h), (25, 25, 25), -1)
    cv2.addWeighted(ov, 0.72, img, 0.28, 0, img)
    for i, (t, col) in enumerate(lines):
        cv2.putText(img, t, (x0 + pad, y0 + pad + fh * (i + 1) - 7), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1,
                    cv2.LINE_AA)


def arc_uv(r, t0, t1, n=120):
    tt = np.linspace(t0, t1, n)
    X, _ = propagate_drag(r["theta"], r["t_ref"], tt)
    return r["cam"].project(X), X


def pre_model(r):
    d = r["drag_pre"]
    if d is not None:
        return d.theta, d.t_ref
    f = r["fit_pre"]
    return f.theta, f.t_ref


def release_info(r):
    po = r.get("pose") or {}
    if np.isfinite(po.get("t_release", np.nan)):
        return po["t_release"], po["release_height"], po["release_speed"], po["release_angle"], "pose"
    rec = r["rec"]
    return r["rel"], rec.release_height, rec.release_speed, rec.release_angle, "first airborne"


def shot_figure(r, clip_path, layout, fracs, out):
    cam, times, uv = r["cam"], r["times"], r["uv"]
    rec = r["rec"]
    t_rel = release_info(r)[0]
    t_rim = r["t_post"] if np.isfinite(r["t_post"]) else r["t_cross"]
    k_show = int(np.clip(np.searchsorted(times, t_rim) + 1, 0, len(times) - 1))
    img = up(read_frame(clip_path, r["start"] + k_show))
    # ghost trail: blend the ball crops of the tracked frames
    cap = cv2.VideoCapture(clip_path)
    trail = np.flatnonzero(np.all(np.isfinite(uv), 1) & (times <= t_rim + 0.05) & (times >= t_rel - 0.02))
    for k in trail[::2]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, r["start"] + int(k))
        ok, f = cap.read()
        if not ok:
            continue
        rr = int(np.ceil(0.6 * r["diam"][k])) + 1
        u, v = np.round(uv[k]).astype(int)
        y0, y1, x0, x1 = max(v - rr, 0), v + rr + 1, max(u - rr, 0), u + rr + 1
        patch = up(f[y0:y1, x0:x1])
        m = np.zeros(patch.shape[:2], np.uint8)
        cv2.circle(m, (int((u - x0 + .5) * SC - .5), int((v - y0 + .5) * SC - .5)), int(r["diam"][k] * SC / 2), 255, -1)
        Y0, X0 = y0 * SC, x0 * SC
        sub = img[Y0:Y0 + patch.shape[0], X0:X0 + patch.shape[1]]
        mm = (m[:sub.shape[0], :sub.shape[1]] > 0)[..., None]
        sub[:] = np.where(mm, (0.55 * patch[:sub.shape[0], :sub.shape[1]] + 0.45 * sub).astype(np.uint8), sub)
    draw_board(img, cam, layout, fracs)
    # detections
    for k in trail:
        cv2.circle(img, tuple(P(uv[k])), int(r["diam"][k] * SC / 2), COL_DET, 1, cv2.LINE_AA)
    # fitted arcs: pre-cutoff model -> observed part (release..cutoff) + predicted part (cutoff..rim)
    th, tr = pre_model(r)
    tt = np.linspace(t_rel, r["cut"], 80)
    X, _ = propagate_drag(th, tr, tt)
    poly(img, cam.project(X), COL_OBS, 3)
    tt = np.linspace(r["cut"], t_rim + 0.02, 60)
    X, _ = propagate_drag(th, tr, tt)
    poly(img, cam.project(X), COL_PRED, 3, dashed=True)
    k_cut = int(np.searchsorted(times, r["cut"]))
    if k_cut < len(uv) and np.all(np.isfinite(uv[min(k_cut, len(uv) - 1)])):
        cv2.drawMarker(img, tuple(P(uv[k_cut])), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 18, 2, cv2.LINE_AA)
    rel_t, rh, rs, ra, rsrc = release_info(r)
    Xr, _ = propagate_drag(r["theta"], r["t_ref"], [rel_t])
    cv2.drawMarker(img, tuple(P(cam.project(Xr)[0])), (255, 0, 255), cv2.MARKER_DIAMOND, 16, 2, cv2.LINE_AA)
    truth = r["label"]
    pred_out = "make" if rec.p_make >= 0.5 else "miss"
    lines = [(f"{r['clip']} shot {r['shot']}   (third-party video, 960x540)", (255, 255, 255)),
             (f"release ({rsrc}): h {rh:.2f} m, v {rs:.1f} m/s, {ra:.0f} deg", (255, 255, 255)),
             (f"shot distance {np.hypot(*Xr[0][:2]):.1f} m, apex {rec.apex:.2f} m", (255, 255, 255)),
             (f"entry angle {rec.entry_angle:.1f} deg, offset {100 * rec.entry_offset:.0f} cm "
              f"(depth {100 * rec.depth_err:+.0f}, lat {100 * rec.lateral_err:+.0f})", (255, 255, 255)),
             (f"physics P(make) {rec.p_make:.2f}, frozen {rec.pred_lead_s:.2f} s before the rim", (0, 200, 255)),
             (f"actual: {truth.upper()}", (80, 255, 80) if truth == "make" else (80, 80, 255)),
             (f"|g| free fit {r['checks'].get('g_free', np.nan):.1f} m/s^2, arc rmse {rec.reproj_rmse:.2f} px",
              (200, 200, 200))]
    text_box(img, lines)
    leg = [("arc fitted on frames before the cutoff (x)", COL_OBS), ("predicted continuation to the rim", COL_PRED),
           ("tracked ball detections", COL_DET), ("rim (calibrated)", COL_RIM), ("board keypoints / layout", (255, 255, 0))]
    h = 26 * len(leg) + 12
    y0 = img.shape[0] - h - 12
    ov = img.copy()
    cv2.rectangle(ov, (12, y0), (450, y0 + h), (25, 25, 25), -1)
    cv2.addWeighted(ov, 0.72, img, 0.28, 0, img)
    y = y0 + 22
    for t, col in leg:
        cv2.line(img, (24, y - 5), (56, y - 5), col, 3, cv2.LINE_AA)
        cv2.putText(img, t, (66, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        y += 26
    cv2.imwrite(out, img)


def strip_figure(r, clip_path, out, n=12, half=36):
    times, uv, cands = r["times"], r["uv"], r["cands"]
    t_rim = r["t_post"] if np.isfinite(r["t_post"]) else r["t_cross"]
    rel_t = release_info(r)[0]
    ks = np.unique(np.linspace(np.searchsorted(times, rel_t - 0.1), min(len(times) - 1, np.searchsorted(times, t_rim + 0.1)), n).astype(int))
    cap = cv2.VideoCapture(clip_path)
    tiles = []
    for k in ks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, r["start"] + int(k))
        ok, f = cap.read()
        if np.all(np.isfinite(uv[k])):
            c = uv[k]
        else:
            X, _ = propagate_drag(r["theta"], r["t_ref"], [times[k]])
            c = r["cam"].project(X)[0]
        u, v = np.clip(np.round(c).astype(int), [half, half], [f.shape[1] - half - 1, f.shape[0] - half - 1])
        crop = f[v - half:v + half, u - half:u + half].copy()
        crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        for d in cands[k]:
            q = (d.center - [u - half, v - half] + 0.5) * 3 - 0.5
            if np.all((q > 0) & (q < 6 * half)):
                cv2.circle(crop, tuple(np.round(q).astype(int)), int(1.5 * d.diameter), (0, 220, 255), 1, cv2.LINE_AA)
        if np.all(np.isfinite(uv[k])):
            q = (uv[k] - [u - half, v - half] + 0.5) * 3 - 0.5
            cv2.circle(crop, tuple(np.round(q).astype(int)), int(1.5 * r["diam"][k]) + 3, (60, 220, 60), 2, cv2.LINE_AA)
        lab = f"t = {times[k] - rel_t:+.2f} s after release"
        tag = "tracked" if np.all(np.isfinite(uv[k])) else ("candidates, not tracked" if cands[k] else "no detection")
        for txt, yy in ((lab, 4), (tag, crop.shape[0] - 26)):
            cv2.rectangle(crop, (0, yy), (crop.shape[1], yy + 22), (30, 30, 30), -1)
            cv2.putText(crop, txt, (6, yy + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(cv2.copyMakeBorder(crop, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    row = np.hstack(tiles[: (len(tiles) + 1) // 2])
    row2 = np.hstack(tiles[(len(tiles) + 1) // 2:])
    w = max(row.shape[1], row2.shape[1])
    pad = lambda a: cv2.copyMakeBorder(a, 0, 0, 0, w - a.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.imwrite(out, np.vstack([pad(row), pad(row2)]))


def side_view(R, out):
    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=220)
    for r in R:
        if not r["ok"]:
            continue
        rel_t = release_info(r)[0]
        t_rim = r["t_post"] if np.isfinite(r["t_post"]) else r["t_cross"]
        tt = np.linspace(rel_t, t_rim + 0.05, 200)
        X, _ = propagate_drag(r["theta"], r["t_ref"], tt)
        X0 = X[0]
        dirv = -X0[:2] / max(np.linalg.norm(X0[:2]), 1e-9)          # horizontal direction release -> rim
        s = (X[:, :2] - X0[:2]) @ dirv
        dist = np.linalg.norm(X0[:2]) - s                             # distance to the rim centre along the shot
        col = "#1a9850" if r["label"] == "make" else "#d73027"
        ax.plot(dist, X[:, 2], color=col, lw=1.4, alpha=0.85)
        ax.plot(dist[0], X[0, 2], "o", color=col, ms=3)
        obs = r["fit_idx"]
        if len(obs):
            Xo, _ = propagate_drag(r["theta"], r["t_ref"], r["times"][obs])
            so = np.linalg.norm(X0[:2]) - (Xo[:, :2] - X0[:2]) @ dirv
            ax.plot(so, Xo[:, 2], ".", color=col, ms=2.5, alpha=0.6)
    ax.plot([-C.RIM_RADIUS, C.RIM_RADIUS], [C.RIM_HEIGHT] * 2, color="#ff7f00", lw=4, solid_capstyle="butt")
    ax.plot([-0.381 - 0.02] * 2, [2.80, 3.92], color="0.3", lw=3)
    ax.set_xlim(5.2, -0.8)
    ax.set_ylim(1.9, 4.6)
    ax.set_aspect("equal")
    ax.set_xlabel("horizontal distance to rim centre [m] (along each shot)")
    ax.set_ylabel("height [m]")
    ax.plot([], [], color="#1a9850", label="made (visual label)")
    ax.plot([], [], color="#d73027", label="missed (visual label)")
    ax.plot([], [], ".", color="0.4", label="frames used in the fit")
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    ax.set_title(f"Recovered metric arcs from single fixed third-party videos ({sum(r['ok'] for r in R)} shots, release to rim)",
                 fontsize=10)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def live_gif(r, clip_path, layout, fracs, out, step=1, scale=0.6):
    """Arc predicted live: at each frame k the drag model is refitted on the observed flight up to k."""
    from hoopvision.pipeline import analyze_flight
    from PIL import Image
    cam, times, uv, diam = r["cam"], r["times"], r["uv"], r["diam"]
    rel_t = release_info(r)[0]
    rel_fit = r["rel"]
    t_rim = r["t_post"] if np.isfinite(r["t_post"]) else r["t_cross"]
    k0 = max(0, int(np.searchsorted(times, rel_t)) - 6)
    k1 = min(len(times) - 1, int(np.searchsorted(times, t_rim)) + 16)
    cap = cv2.VideoCapture(clip_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, r["start"] + k0)
    frames_out = []
    last = None
    rng = np.random.default_rng(0)
    for k in range(k0, k1 + 1):
        ok, f = cap.read()
        if not ok:
            break
        img = f.copy()
        Wd = img.shape[1]
        if times[k] <= r["t_end"] + 1e-9:
            nobs = int((np.all(np.isfinite(uv[:k + 1]), 1) & (times[:k + 1] > rel_fit)).sum())
            if nobs >= 6:
                try:
                    fit, drag, ent, p = analyze_flight(cam, uv, diam, times, rel_fit, cutoff_time=times[k],
                                                       n_mc=300, rng=rng)
                    if drag is not None:
                        last = (drag.theta, drag.t_ref, ent, p, times[k])
                except Exception:
                    pass
        tr = np.flatnonzero(np.all(np.isfinite(uv[:k + 1]), 1))
        for j in tr:
            cv2.circle(img, tuple(np.round(uv[j]).astype(int)), 2, (255, 255, 255), -1, cv2.LINE_AA)
        Xrim = C.rim_points_world(72)
        cv2.polylines(img, [np.round(cam.project(np.vstack([Xrim, Xrim[:1]]))).astype(np.int32)], False, COL_RIM, 1,
                      cv2.LINE_AA)
        txt = [(f"{r['clip']} shot {r['shot']}  frame {k - k0}", (255, 255, 255))]
        if last is not None:
            th, trf, ent, p, tk = last
            tt = np.linspace(tk, (trf + ent.tau) if ent is not None and ent.reaches_rim else tk + 0.6, 50)
            X, _ = propagate_drag(th, trf, tt)
            q = cam.project(X)
            for a, b in zip(q[:-1:2], q[1::2]):
                cv2.line(img, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), COL_PRED, 2, cv2.LINE_AA)
            frozen = tk <= r["cut"] + 1e-9
            if ent is not None and ent.reaches_rim:
                txt.append((f"predicted entry {ent.angle_deg:.0f} deg, offset {100 * ent.offset:.0f} cm", COL_PRED))
                txt.append((f"time to rim {trf + ent.tau - tk:+.2f} s   P(make) {p:.2f}", COL_PRED))
            if not frozen:
                txt.append((f"(official prediction frozen {r['rec'].pred_lead_s:.2f} s before rim: "
                            f"P={r['rec'].p_make:.2f})", (200, 200, 200)))
        if times[k] > t_rim:
            txt.append((f"actual: {r['label'].upper()}", (80, 255, 80) if r["label"] == "make" else (80, 80, 255)))
        text_box(img, txt, org=(8, 8), scale=0.5, pad=6)
        if scale != 1.0:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        frames_out.append(Image.fromarray(img[..., ::-1]))
    fps = r["fps"]
    mp4 = out.replace(".gif", ".mp4")
    h, w = np.asarray(frames_out[0]).shape[:2]
    vw = cv2.VideoWriter(mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps / 2, (w - w % 2, h - h % 2))
    for fr in frames_out:
        vw.write(np.asarray(fr)[: h - h % 2, : w - w % 2, ::-1].copy())
    vw.release()
    frames_out = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in frames_out]
    frames_out[0].save(out, save_all=True, append_images=frames_out[1:], duration=int(1000 / fps * 2), loop=0,
                       optimize=True)
    return len(frames_out)


def calib_panel(views, bg_dir, calib_dir, ann, out, variant="W170"):
    from hoopvision.app.calib_io import load_calibration
    sys.path.insert(0, os.path.dirname(__file__))
    from real_video_calibrate import draw_qa
    tiles = []
    for v in views:
        bg = cv2.imread(os.path.join(bg_dir, f"bg_{v}.png"))
        d = json.load(open(os.path.join(calib_dir, f"{v}_{variant}.json")))
        cam = load_calibration(os.path.join(calib_dir, f"{v}_{variant}.json")).camera
        an = ann["views"][v]
        fr = np.vstack([WHITE_FRACS, ann["boards"][an["board"]]["square_fracs"]])
        q = draw_qa(bg, cam, d["layout"], fr, np.vstack([an["white_field"], an["square_center"]]), an["rim"], scale=2)
        # inset: zoom of the board
        cu, cv_ = cam.project(np.array([[0, -0.38, 3.4]]))[0] * 2
        x0, y0 = int(np.clip(cu - 150, 0, q.shape[1] - 300)), int(np.clip(cv_ - 150, 0, q.shape[0] - 300))
        inset = cv2.resize(q[y0:y0 + 300, x0:x0 + 300], (600, 600), interpolation=cv2.INTER_CUBIC)
        full = cv2.resize(q, (1280, 720), interpolation=cv2.INTER_AREA)
        inset = cv2.resize(inset, (720, 720))
        txt = (f"{v}: f = {cam.f:.0f} px, camera ({cam.center[0]:.1f}, {cam.center[1]:.1f}, {cam.center[2]:.2f}) m, "
               f"keypoint rmse {d['kp_rmse']:.2f} px, rim rmse {d['rim_rmse']:.2f} px")
        t = np.hstack([full, inset])
        cv2.rectangle(t, (0, 0), (1280, 48), (30, 30, 30), -1)
        cv2.putText(t, txt, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(cv2.copyMakeBorder(t, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    cv2.imwrite(out, np.vstack(tiles))


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--clips-dir", required=True)
    ap.add_argument("--bg-dir", required=True)
    ap.add_argument("--calib-dir", default="results/real_video/calib")
    ap.add_argument("--ann", default="results/real_video/annotations.json")
    ap.add_argument("--out", default="results/real_video/figures")
    ap.add_argument("--best", default="A1:4,B:3,C:1")
    ap.add_argument("--gif", default="A1:4")
    ap.add_argument("--variant", default="W170")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = pickle.load(open(a.pkl, "rb"))
    ann = json.load(open(a.ann))
    view_of = {"A1": "A1", "A2": "A1", "A3": "A3", "B": "B", "C": "C"}

    def lay(clip):
        d = json.load(open(os.path.join(a.calib_dir, f"{view_of[clip]}_{a.variant}.json")))
        an = ann["views"][view_of[clip]]
        return d["layout"], np.vstack([WHITE_FRACS, ann["boards"][an["board"]]["square_fracs"]])

    side_view(R, os.path.join(a.out, "side_view.png"))
    calib_panel(["A1", "A3", "B", "C"], a.bg_dir, a.calib_dir, ann, os.path.join(a.out, "calibration_qa.png"),
                a.variant)
    for spec in a.best.split(","):
        clip, n = spec.split(":")
        r = next(x for x in R if x["clip"] == clip and x["shot"] == int(n))
        path = os.path.join(a.clips_dir, f"{clip}.mp4")
        L, fr = lay(clip)
        shot_figure(r, path, L, fr, os.path.join(a.out, f"shot_{clip}_{n}.png"))
        strip_figure(r, path, os.path.join(a.out, f"strip_{clip}_{n}.png"))
    for spec in a.gif.split(","):
        clip, n = spec.split(":")
        r = next(x for x in R if x["clip"] == clip and x["shot"] == int(n))
        L, fr = lay(clip)
        k = live_gif(r, os.path.join(a.clips_dir, f"{clip}.mp4"), L, fr, os.path.join(a.out, f"live_{clip}_{n}.gif"))
        print("gif frames", k)


if __name__ == "__main__":
    main()
