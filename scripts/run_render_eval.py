#!/usr/bin/env python3
"""Full-vision evaluation on rendered videos (two synchronised phones).

    python scripts/run_render_eval.py --shots 16 --workers 4 --out results/render_eval

Per shot: render the same shot from two phones; run the complete single-view
pipeline on phone A (backboard keypoints -> calibration, colour+motion ball
detector, Kalman tracking, release from pose, online cutoff, drag fit).
Reports:
  * calibration success rate and accuracy (classical Canny/RANSAC/TLS keypoints)
  * ball detection AP@IoU0.5 and AP@(centre within 0.25 diameter)
  * tracking error with vs without the Kalman filter (ablation)
  * single-view 3-D error vs TRUE 3-D and vs the two-view triangulated
    PSEUDO-ground-truth -- validating the evaluation protocol of the proposal.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hoopvision import constants as C  # noqa: E402
from hoopvision.data.render import render_shot  # noqa: E402
from hoopvision.data.synthetic import ShooterProfile, sample_camera, sample_shot  # noqa: E402
from hoopvision.geometry.triangulation import triangulate_track  # noqa: E402
from hoopvision.physics.drag_fit import entry_drag  # noqa: E402
from hoopvision.pipeline import (CalibrationError, analyze_flight, calibrate_video, choose_cutoff,  # noqa: E402
                                 detect_candidates, track_ball)
from hoopvision.pose.kinematics import detect_release  # noqa: E402
from hoopvision.vision.boxes import average_precision  # noqa: E402


def gt_boxes(uv, d):
    return np.c_[uv - d[:, None] / 2, uv + d[:, None] / 2]


def one(seed):
    import warnings
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(seed)
    fps = 60.0
    gt = sample_shot(rng, ShooterProfile(), fps=fps)
    camA = sample_camera(rng, shooter_pos=gt.shooter_pos)
    camB = sample_camera(rng, shooter_pos=gt.shooter_pos)
    for _ in range(50):  # the second phone should look from a clearly different direction
        ang = np.degrees(np.arccos(np.clip((camA.center - C.RIM_CENTER) @ (camB.center - C.RIM_CENTER)
                                           / np.linalg.norm(camA.center - C.RIM_CENTER) / np.linalg.norm(camB.center - C.RIM_CENTER), -1, 1)))
        if ang > 40:
            break
        camB = sample_camera(rng, shooter_pos=gt.shooter_pos)
    fa, ga = render_shot(camA, gt, rng, fps)
    fb, gb = render_shot(camB, gt, rng, fps)
    times = np.arange(len(fa)) / fps
    out = {"seed": seed, "made": bool(gt.made)}
    true_entry, _ = entry_drag(np.r_[gt.release_point, gt.release_velocity])
    flight = (gt.times > 0) & (gt.times < true_entry.tau)
    results = {}
    for name, frames, cam_true, g2 in (("A", fa, camA, ga), ("B", fb, camB, gb)):
        r = {}
        try:
            cal, bg = calibrate_video(frames)
            r["f_err_pct"] = 100 * (cal.camera.f / cam_true.f - 1)
            r["center_err_cm"] = 100 * np.linalg.norm(cal.camera.center - cam_true.center)
        except (CalibrationError, RuntimeError, np.linalg.LinAlgError, ValueError) as ex:
            r["calib_error"] = repr(ex)
            results[name] = (r, None, None, None, None)
            continue
        cands = detect_candidates(frames, bg)
        # detection AP over frames where the ball is in view
        vis = (g2["ball_uv"][:, 0] > 0) & (g2["ball_uv"][:, 0] < cam_true.width)
        gtb = [gt_boxes(g2["ball_uv"][k:k + 1], g2["ball_diam"][k:k + 1]) if vis[k] else np.zeros((0, 4))
               for k in range(len(frames))]
        dets = [(np.array([d.box for d in c]).reshape(-1, 4), np.array([d.score for d in c])) for c in cands]
        r["ap50"] = average_precision(dets, gtb, 0.5)["ap"]
        r["ap_center"] = average_precision(dets, gtb, center_dist=0.25 * float(np.median(g2["ball_diam"])))["ap"]
        uv, diam, _ = track_ball(cands, fps)
        # no-Kalman ablation: best-scoring detection per frame
        uv_nk = np.array([c[0].center if len(c) else [np.nan, np.nan] for c in cands])
        fl_idx = np.flatnonzero(flight)
        for tag, U in (("kf", uv), ("nokf", uv_nk)):
            e = np.linalg.norm(U[fl_idx] - g2["ball_uv"][fl_idx], axis=1)
            r[f"track_err_px_{tag}"] = float(np.nanmedian(e))
            r[f"track_cover_{tag}"] = float(np.mean(np.isfinite(e)))
            r[f"track_gross_{tag}"] = float(np.nanmean(e > 10))
        kp = g2["keypoints"] + rng.normal(0, 2.0, g2["keypoints"].shape)
        rel = detect_release(kp, uv, np.where(np.isfinite(diam), diam, np.nanmedian(diam)), times)
        rel = times[np.flatnonzero(np.isfinite(uv[:, 0]))[0]] if not np.isfinite(rel) else rel
        r["release_err_ms"] = 1000 * (rel + gt.times[0])
        results[name] = (r, cal, uv, diam, rel)
    rA = results["A"]
    out["A"], out["B"] = results["A"][0], results["B"][0]
    if rA[1] is None:
        return out
    cal, uv, diam, rel = rA[1], rA[2], rA[3], rA[4]
    cut = choose_cutoff(cal.camera, uv, diam, times, rel, 0.2)
    fit, drag, ent, p = analyze_flight(cal.camera, uv, diam, times, rel, cutoff_time=cut, rng=rng, n_mc=500)
    if drag is None:
        return out
    k = np.flatnonzero(flight)
    Xh = drag.position(times[k])
    out["A"]["err3d_true_cm"] = float(np.median(100 * np.linalg.norm(Xh - gt.ball[k], axis=1)))
    if ent.reaches_rim and true_entry.reaches_rim:
        out["A"]["entry_err_cm"] = 100 * float(np.linalg.norm(ent.point[:2] - true_entry.point[:2]))
        out["A"]["angle_err_deg"] = float(ent.angle_deg - true_entry.angle_deg)
    out["A"]["p_make"] = float(p)
    # two-view pseudo ground truth (each phone with its OWN estimated calibration)
    if results["B"][1] is not None:
        Xpg, _ = triangulate_track([cal.camera, results["B"][1].camera], [uv, results["B"][2]])
        ok = np.all(np.isfinite(Xpg[k]), axis=1)
        if ok.sum() > 5:
            out["pseudo_gt_err_cm"] = float(np.median(100 * np.linalg.norm(Xpg[k][ok] - gt.ball[k][ok], axis=1)))
            out["A"]["err3d_vs_pseudo_cm"] = float(np.median(100 * np.linalg.norm(Xh[ok] - Xpg[k][ok], axis=1)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=16)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="results/render_eval")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        res = pool.map(one, [a.seed * 1000 + i for i in range(a.shots)])
    with open(f"{a.out}/records.json", "w") as fh:
        json.dump(res, fh, default=float, indent=1)

    def col(view, key):
        return np.array([r[view][key] for r in res if key in r.get(view, {})], float)

    n_views = 2 * len(res)
    n_cal = sum(1 for r in res for v in "AB" if "f_err_pct" in r.get(v, {}))
    calib_ok = [(r[v]["f_err_pct"], r[v]["center_err_cm"]) for r in res for v in "AB" if "f_err_pct" in r.get(v, {})]
    good = [c for c in calib_ok if abs(c[0]) < 5 and c[1] < 50]

    def med(x):
        return f"{np.median(x):.2f}" if len(x) else "n/a"

    rep = f"""# Rendered-video evaluation (full vision stack)

{len(res)} shots x 2 phones, 60 fps, 1280x720, runtime {time.time() - t0:.0f} s.

## Calibration from pixels (classical backboard keypoints + RANSAC/PnP/LM + rim)
* plausible calibrations: {n_cal}/{n_views} views; accurate (|f err| < 5 %, centre < 50 cm): {len(good)}/{n_views}
* among plausible: median |f err| {med(np.abs([c[0] for c in calib_ok]))} %, median centre error {med([c[1] for c in calib_ok])} cm

## Ball detection and tracking (phones A and B pooled)
| metric | value |
|---|---|
| AP @ IoU 0.5 | {med(np.r_[col('A', 'ap50'), col('B', 'ap50')])} |
| AP @ centre < 0.25 D | {med(np.r_[col('A', 'ap_center'), col('B', 'ap_center')])} |
| track error, Kalman (px, median) | {med(np.r_[col('A', 'track_err_px_kf'), col('B', 'track_err_px_kf')])} |
| track error, no Kalman (px, median) | {med(np.r_[col('A', 'track_err_px_nokf'), col('B', 'track_err_px_nokf')])} |
| gross errors > 10 px, Kalman / no Kalman | {med(np.r_[col('A', 'track_gross_kf'), col('B', 'track_gross_kf')])} / {med(np.r_[col('A', 'track_gross_nokf'), col('B', 'track_gross_nokf')])} |
| flight coverage, Kalman / no Kalman | {med(np.r_[col('A', 'track_cover_kf'), col('B', 'track_cover_kf')])} / {med(np.r_[col('A', 'track_cover_nokf'), col('B', 'track_cover_nokf')])} |
| release-time error from pose (ms, median) | {med(np.r_[col('A', 'release_err_ms'), col('B', 'release_err_ms')])} |

## Single-view 3-D (phone A, prediction 0.2 s before the rim)
| metric | median |
|---|---|
| 3-D error vs TRUE trajectory (cm) | {med(col('A', 'err3d_true_cm'))} |
| entry-point error (cm) | {med(col('A', 'entry_err_cm'))} |
| entry-angle error (deg, abs) | {med(np.abs(col('A', 'angle_err_deg')))} |
| two-view pseudo-GT error vs truth (cm) | {med(np.array([r['pseudo_gt_err_cm'] for r in res if 'pseudo_gt_err_cm' in r]))} |
| single-view error measured against pseudo-GT (cm) | {med(col('A', 'err3d_vs_pseudo_cm'))} |

The last two rows validate the proposal's protocol: the triangulated second-phone
"pseudo ground truth" is itself only as good as the two calibrations, so its error
must be well below the single-view error for it to be a meaningful reference.
"""
    with open(f"{a.out}/report.md", "w") as fh:
        fh.write(rep)
    print(rep)


if __name__ == "__main__":
    main()
