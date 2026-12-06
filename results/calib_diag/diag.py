#!/usr/bin/env python3
"""Backboard-keypoint / calibration diagnostic harness.

    python results/calib_diag/diag.py --n 40 --workers 2 --out results/calib_diag/after.json

For N random (shot, camera) pairs: render ONE static frame (shooter present,
no ball) with the project renderer, run detect_backboard on it, and compare the
8 keypoints with the ground-truth projections cam.project(backboard_keypoints_world()).
Then calibrate (keypoints + rim, as calibrate_video does) and record f / centre errors.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from hoopvision import constants as C  # noqa: E402
from hoopvision.data.render import Renderer  # noqa: E402
from hoopvision.data.synthetic import ShooterProfile, sample_camera, sample_shot  # noqa: E402


def one(seed):
    import warnings
    warnings.filterwarnings("ignore")
    from hoopvision.pipeline import calibrate_video
    from hoopvision.vision.backboard import detect_backboard
    rng = np.random.default_rng(seed)
    gt = sample_shot(rng, ShooterProfile())
    cam = sample_camera(rng, shooter_pos=gt.shooter_pos)
    img = Renderer(cam, rng).frame(None, gt.skeleton[0])
    true = cam.project(C.backboard_keypoints_world())
    # geometric descriptors of the view
    n = cam.R @ np.array([0, 1.0, 0])                        # board normal in camera frame
    Xc = cam.to_camera(np.array([[0, C.BACKBOARD_Y, 3.43]]))[0]
    obliq = float(np.degrees(np.arccos(abs(n @ Xc) / np.linalg.norm(Xc))))
    width_px = float(np.linalg.norm(true[0] - true[1]))
    rec = {"seed": int(seed), "obliquity_deg": obliq, "board_width_px": width_px, "f_true": cam.f}
    t0 = time.time()
    try:
        kp = detect_backboard(img)
        e = np.linalg.norm(kp - true, axis=1)
        rec["kp_err"] = [float(v) if np.isfinite(v) else 1e9 for v in e]
    except Exception as ex:  # noqa: BLE001
        rec["detect_error"] = repr(ex)
    rec["t_detect"] = time.time() - t0
    try:
        cal, _ = calibrate_video([img], keypoints=np.array(kp) if "kp_err" in rec else None)
        rec["f_err_pct"] = float(100 * (cal.camera.f / cam.f - 1))
        rec["center_err_cm"] = float(100 * np.linalg.norm(cal.camera.center - cam.center))
        rec["rmse"] = cal.reproj_rmse
    except Exception as ex:  # noqa: BLE001
        rec["calib_error"] = repr(ex)
    return rec


def summarise(res):
    N = len(res)
    det = [r for r in res if "kp_err" in r]
    mx = np.array([max(r["kp_err"]) for r in det])
    allk = np.concatenate([r["kp_err"] for r in det]) if det else np.zeros(0)
    cal = [r for r in res if "f_err_pct" in r]
    acc = [r for r in cal if abs(r["f_err_pct"]) < 5 and r["center_err_cm"] < 50]
    lines = [f"views: {N}; detected: {len(det)}",
             f"all 8 keypoints < 1 px: {np.sum(mx < 1)}/{N};  < 2 px: {np.sum(mx < 2)}/{N};  < 5 px: {np.sum(mx < 5)}/{N}",
             "per-keypoint error percentiles (px) 50/75/90/95: " + ", ".join(f"{np.percentile(allk, p):.2f}" for p in (50, 75, 90, 95)) if len(allk) else "",
             f"plausible calibrations: {len(cal)}/{N}; accurate (|f|<5%, centre<50cm): {len(acc)}/{N}",
             (f"median |f err| {np.median(np.abs([r['f_err_pct'] for r in cal])):.2f} %, median centre err "
              f"{np.median([r['center_err_cm'] for r in cal]):.1f} cm") if cal else "",
             f"mean detect time {np.mean([r['t_detect'] for r in res]):.2f} s"]
    bad = [r for r in res if "kp_err" not in r or max(r["kp_err"]) >= 2]
    lines.append("failures (seed, obliquity deg, board width px, max kp err / error):")
    for r in bad:
        lines.append(f"  {r['seed']}: obl {r['obliquity_deg']:.0f}, w {r['board_width_px']:.0f}px, "
                     + (f"max {max(r['kp_err']):.1f}px per-kp {np.round(r['kp_err'], 1).tolist()}" if 'kp_err' in r else r['detect_error']))
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="results/calib_diag/diag.json")
    a = ap.parse_args()
    with Pool(a.workers) as p:
        res = p.map(one, [a.seed + i for i in range(a.n)])
    json.dump(res, open(a.out, "w"), indent=1)
    s = summarise(res)
    open(a.out.replace(".json", ".txt"), "w").write(s + "\n")
    print(s)
