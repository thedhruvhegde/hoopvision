#!/usr/bin/env python
r"""Calibrate the third-party real clips from hand annotations (results/real_video/annotations.json).

All views of the same board model share ONE board layout (W, Hh, z_top), fitted jointly with one
camera per view (hoopvision.realvideo.calib.fit_layout_multiview); the rim's standard size and
height fix the metric scale.  Variants (focal prior / layout constraint) are written side by side
so downstream results can report their sensitivity:

    free        no focal prior
    f26         26 mm-equivalent phone default, sigma 15 %   (the main variant)
    f26m10      focal pinned at 0.9 x 26 mm-eq  (sigma 1 %)
    f26p10      focal pinned at 1.1 x 26 mm-eq  (sigma 1 %)
    W170        f26 + layout width pinned to 1.70 m (a 1.80 x 1.20 m board with a 5 cm frame)

    python scripts/real_video_calibrate.py --out results/real_video/calib
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hoopvision import constants as C  # noqa: E402
from hoopvision.app.calib_io import camera_to_dict  # noqa: E402
from hoopvision.calib_tools import _draw_polyline_3d, focal_px_from_35mm  # noqa: E402
from hoopvision.geometry.calibration import calibrate_from_backboard  # noqa: E402
from hoopvision.realvideo.calib import (WHITE_FRACS, fit_layout_calibration, fit_layout_multiview,  # noqa: E402
                                        layout_world)

VARIANTS = {
    "free": dict(f_scale=None, f_sigma=None, W=None),
    "f26": dict(f_scale=1.0, f_sigma=0.15, W=None),
    "f26m10": dict(f_scale=0.9, f_sigma=0.01, W=None),
    "f26p10": dict(f_scale=1.1, f_sigma=0.01, W=None),
    "W170": dict(f_scale=1.0, f_sigma=0.15, W=1.70),
}


def draw_qa(img, cam, layout, fracs, img_pts=None, rim_pts=None, scale=2):
    """QA overlay at `scale` x resolution: fitted board layout (cyan), shooter's square (cyan),
    rim (orange), 1 m floor grid (green), vertical rim-centre-to-floor line, clicked keypoints (magenta)
    vs model projections (white)."""
    big = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    K = cam.K.copy()
    K[:2] *= scale
    K[0, 2] += 0.5 * (scale - 1)
    K[1, 2] += 0.5 * (scale - 1)
    from hoopvision.geometry.camera import Camera
    cs = Camera(K, cam.R, cam.t, cam.width * scale, cam.height * scale)
    for x in np.arange(-8, 8.01, 1.0):
        _draw_polyline_3d(big, cs, np.array([[x, -1.5, 0], [x, 10, 0]]), (60, 170, 60), 1, 24)
    for y in np.arange(-1, 10.01, 1.0):
        _draw_polyline_3d(big, cs, np.array([[-8, y, 0], [8, y, 0]]), (60, 170, 60), 1, 24)
    W, Hh, zt = layout["W"], layout["Hh"], layout["ztop"]
    X = layout_world(W, Hh, zt, WHITE_FRACS)
    _draw_polyline_3d(big, cs, np.vstack([X, X[:1]]), (255, 255, 0), 1, 4)
    S = layout_world(W, Hh, zt, fracs[4:8])
    _draw_polyline_3d(big, cs, np.vstack([S, S[:1]]), (255, 255, 0), 1, 4)
    _draw_polyline_3d(big, cs, C.rim_points_world(96)[list(range(96)) + [0]], (0, 140, 255), 2, 1)
    _draw_polyline_3d(big, cs, np.array([[0, 0, 0], [0, 0, C.RIM_HEIGHT]]), (220, 220, 220), 1, 8)
    if img_pts is not None:
        P = cs.project(layout_world(W, Hh, zt, fracs))
        for p, q in zip(np.asarray(img_pts) * scale, P):
            cv2.circle(big, tuple(np.round(p).astype(int)), 5, (255, 0, 255), 1, cv2.LINE_AA)
            cv2.circle(big, tuple(np.round(q).astype(int)), 1, (255, 255, 255), -1, cv2.LINE_AA)
    if rim_pts is not None:
        for p in np.asarray(rim_pts) * scale:
            cv2.drawMarker(big, tuple(np.round(p).astype(int)), (255, 0, 255), cv2.MARKER_CROSS, 6, 1)
    return big


def main(argv=None):
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", default="results/real_video/annotations.json")
    ap.add_argument("--bg-dir", required=True, help="directory with bg_<view>.png median backgrounds")
    ap.add_argument("--out", default="results/real_video/calib")
    ap.add_argument("--views", help="comma list (default: all)")
    a = ap.parse_args(argv)
    A = json.load(open(a.ann))
    os.makedirs(a.out, exist_ok=True)
    names = a.views.split(",") if a.views else list(A["views"])
    summary = {}
    for vn, cfg in VARIANTS.items():
        views = []
        for v in names:
            an = A["views"][v]
            bg = cv2.imread(os.path.join(a.bg_dir, f"bg_{v}.png"))
            H, W = bg.shape[:2]
            fr = np.vstack([WHITE_FRACS, A["boards"][an["board"]]["square_fracs"]])
            img = np.vstack([an["white_field"], an["square_center"]])
            rim = np.array(an["rim"], float)
            f26 = focal_px_from_35mm(26, W, H)
            lay0 = (1.70, 1.10, 3.90)
            c0 = calibrate_from_backboard(img, (W, H), plane_pts=layout_world(*lay0, fr)[:, [0, 2]],
                                          focal_prior=(f26, 0.1 * f26), ransac_threshold=5).camera
            c0 = fit_layout_calibration(img, fr, (W, H), c0, rim, (f26, 0.06 * f26), lay0, sigma_rim=0.7).camera
            prior = None if cfg["f_scale"] is None else (cfg["f_scale"] * f26, cfg["f_sigma"] * cfg["f_scale"] * f26)
            views.append(dict(name=v, img_pts=img, fracs=fr, rim_pts=rim, image_size=(W, H), cam0=c0,
                              focal_prior=prior, bg=bg))
        lp = {"W": (cfg["W"], 0.005)} if cfg["W"] else None
        out, lay, sd = fit_layout_multiview(views, (1.70, 1.10, 3.90), layout_prior=lp)
        summary[vn] = {"layout": lay, "layout_sd": sd, "views": {}}
        for v, L in zip(views, out):
            c = L.camera
            d = camera_to_dict(c, f"manual-layout:{vn}", L.kp_rmse, L.focal_prior)
            d.update({"layout": lay, "layout_sd": sd, "kp_rmse": L.kp_rmse, "rim_rmse": L.rim_rmse,
                      "f_sd": L.sd["f"], "center": c.center.tolist()})
            with open(os.path.join(a.out, f"{v['name']}_{vn}.json"), "w") as fh:
                json.dump(d, fh, indent=1)
            summary[vn]["views"][v["name"]] = {"f": c.f, "f_sd": L.sd["f"], "center": c.center.round(3).tolist(),
                                               "kp_rmse": L.kp_rmse, "rim_rmse": L.rim_rmse,
                                               "hfov_deg": float(2 * np.degrees(np.arctan(c.width / 2 / c.f)))}
            if vn == "f26":
                cv2.imwrite(os.path.join(a.out, f"qa_{v['name']}.png"),
                            draw_qa(v["bg"], c, lay, v["fracs"], v["img_pts"], v["rim_pts"]))
        print(vn, json.dumps({k: round(x, 3) for k, x in lay.items()}),
              {v: (round(s["f"]), np.round(s["center"], 2).tolist(), round(s["kp_rmse"], 2), round(s["rim_rmse"], 2))
               for v, s in summary[vn]["views"].items()})
    with open(os.path.join(a.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)


if __name__ == "__main__":
    main()
