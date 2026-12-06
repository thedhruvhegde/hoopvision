#!/usr/bin/env python
r"""Analyse every labelled real shot (results/real_video/labels.json) with every calibration variant.

    python scripts/real_video_analyze.py --clips-dir CLIPS --bg-dir BG --out results/real_video

CLIPS/<clip>.mp4 and BG/bg_<clip>.png (median background).  Writes per_shot.json (all variants)
and shots_<variant>.pkl (main-variant intermediates for the figures).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import warnings
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hoopvision.app.calib_io import load_calibration  # noqa: E402
from hoopvision.realvideo.detector import DarkRedBallDetector  # noqa: E402
from hoopvision.realvideo.shot import analyze_real_shot  # noqa: E402

CALIB_VIEW = {"A1": "A1", "A2": "A1", "A3": "A3", "B": "B", "C": "C"}   # A2 was filmed from the same tripod as A1 (shift < 0.05 px)
PRE, POST = 42, 35
_POSE = None


def read_frames(path, a, b):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a)
    fr = []
    for _ in range(a, b):
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f)
    return fr, cap.get(cv2.CAP_PROP_FPS)


def job(args):
    warnings.filterwarnings("ignore")
    clip, shot, variant, a_ = args
    path = os.path.join(a_["clips_dir"], f"{clip}.mp4")
    n = int(cv2.VideoCapture(path).get(cv2.CAP_PROP_FRAME_COUNT))
    s, e = max(0, shot["rim_frame"] - PRE), min(n, shot["rim_frame"] + POST)
    frames, fps = read_frames(path, s, e)
    fps = (a_.get("fps_override") or {}).get(clip, fps)
    cal = load_calibration(os.path.join(a_["calib_dir"], f"{CALIB_VIEW[clip]}_{variant}.json")).result
    bg = cv2.imread(os.path.join(a_["bg_dir"], f"bg_{clip}.png"))
    pose = None
    if a_.get("pose"):
        from hoopvision.learned.pose import PoseEstimator
        global _POSE
        if _POSE is None:
            _POSE = PoseEstimator("pose", threads=1)
        pose = _POSE
    r = analyze_real_shot(frames, fps, cal, DarkRedBallDetector(), bg=bg, start_frame=s,
                          shot_index=shot["shot"], track_until=shot["rim_frame"] - s + 3, pose=pose)
    r.update(clip=clip, shot=shot["shot"], label=shot["label"], variant=variant, start=s, fps=fps,
             cam=cal.camera, outcome_label=r.get("label"))
    return r


def summarize(r):
    d = {"clip": r["clip"], "shot": r["shot"], "variant": r["variant"], "truth": r["label"], "ok": r["ok"],
         "error": r.get("error", "")}
    if not r["ok"]:
        return d
    rec = r["rec"]
    d.update({k: getattr(rec, k) for k in ("release_height", "release_speed", "release_angle", "shot_distance",
                                           "apex", "entry_angle", "entry_speed", "depth_err", "lateral_err",
                                           "entry_offset", "reaches_rim", "p_make", "pred_lead_s",
                                           "pred_entry_angle", "pred_depth_err", "pred_lateral_err",
                                           "outcome", "outcome_conf", "outcome_method", "reproj_rmse",
                                           "n_tracked", "view_angle", "release_x", "release_y")})
    d.update(r["checks"])
    d["release_frame"] = r["start"] + r["rel"] * r["fps"]
    po = r.get("pose") or {}
    for k in ("t_release", "release_height", "release_speed", "release_angle", "shot_distance", "wrist_found", "error"):
        if k in po:
            d["pose_" + k] = po[k]
    if np.isfinite(po.get("t_release", np.nan)):
        d["pose_release_frame"] = r["start"] + po["t_release"] * r["fps"]
    d["rim_cross_frame"] = r["start"] + r["t_post"] * r["fps"] if np.isfinite(r["t_post"]) else None
    return {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips-dir", required=True)
    ap.add_argument("--bg-dir", required=True)
    ap.add_argument("--calib-dir", default="results/real_video/calib")
    ap.add_argument("--labels", default="results/real_video/labels.json")
    ap.add_argument("--out", default="results/real_video")
    ap.add_argument("--variants", default="f26,free,f26m10,f26p10,W170")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--fps-override", help='JSON, e.g. {"A2": 15} (time base of a re-timed clip)')
    ap.add_argument("--pose", action="store_true", help="release time from YOLOv8-pose (hoopvision.learned)")
    ap.add_argument("--tag", default="", help="suffix for the output files")
    a = ap.parse_args()
    L = json.load(open(a.labels))
    variants = a.variants.split(",")
    cfg = {"clips_dir": a.clips_dir, "bg_dir": a.bg_dir, "calib_dir": a.calib_dir,
           "fps_override": json.loads(a.fps_override) if a.fps_override else {}, "pose": a.pose}
    jobs = [(c, s, v, cfg) for v in variants for c in L if not c.startswith("_") for s in L[c]]
    with Pool(min(2, a.workers)) as pool:
        res = pool.map(job, jobs, chunksize=1)
    rows = [summarize(r) for r in res]
    with open(os.path.join(a.out, f"per_shot{a.tag}.json"), "w") as fh:
        json.dump(rows, fh, indent=1, default=float)
    keep = [r for r in res if r["variant"] == variants[0]]
    for r in keep:
        r.pop("bg", None)
    with open(os.path.join(a.out, f"shots_{variants[0]}{a.tag}.pkl"), "wb") as fh:
        pickle.dump(keep, fh)
    for d in rows:
        if d["variant"] != variants[0]:
            continue
        if not d["ok"]:
            print(d["clip"], d["shot"], "FAILED", d["error"])
            continue
        print(f"{d['clip']}#{d['shot']} truth={d['truth']:4s} out={d['outcome']:7s} p={d['p_make']:.2f} "
              f"relH={d['release_height']:.2f} v={d['release_speed']:.2f} ang={d['release_angle']:.1f} "
              f"dist={d['shot_distance']:.2f} entry={d.get('entry_angle') or float('nan'):.1f} "
              f"off={d.get('entry_offset') or float('nan'):.2f} |g|={d.get('g_free', float('nan')):.2f} "
              f"tilt={d.get('a_tilt_deg', float('nan')):.0f} sc={d.get('scale_ratio', float('nan')):.2f} "
              f"rmse={d['reproj_rmse']:.2f} n={d['n_tracked']} nfree={d.get('n_free')}")


if __name__ == "__main__":
    main()
