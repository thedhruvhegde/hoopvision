#!/usr/bin/env python3
"""Learned detector / pose evaluation on rendered synthetic video (same shots as run_render_eval.py).

    python scripts/learned_eval.py --job base       --shots 12 --workers 2   # classical detector, calibration,
                                                                              # pose net, release-time baselines
    python scripts/learned_eval.py --job coco       --shots 12 --workers 2   # one job per learned detector
    python scripts/learned_eval.py --job basketball --shots 12 --workers 2
    python scripts/learned_eval.py --job finetuned  --shots 12 --workers 2
    python scripts/learned_eval.py --report                                   # tables + figures

Shots are generated exactly as in scripts/run_render_eval.py (seed*1000 + i, phones A and B).
Per view and detector: ball AP@IoU0.5 and AP@(centre < 0.25 D), rim AP@0.5 (detectors with a rim
class), pooled PR curves; then the detector replaces the classical one in the unchanged pipeline
(track_ball -> release -> online cutoff -> drag fit) using the base job's classical calibration
and GT-keypoint release, giving tracking error and phone-A entry-point error.
Release time: GT 2-D keypoints + 2 px noise (baseline, as run_render_eval) vs pose network vs
pose-free.  Elbow/knee angles at the true release: pose network vs GT 2-D skeleton.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # 1 BLAS thread per worker
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import glob
import json  # noqa: E402
import pickle
import sys
import time
from multiprocessing import Pool

import cv2  # noqa: E402
import numpy as np  # noqa: E402

cv2.setNumThreads(1)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hoopvision import constants as C  # noqa: E402
from hoopvision.data.render import render_shot  # noqa: E402
from hoopvision.data.synthetic import ShooterProfile, sample_camera, sample_shot  # noqa: E402
from hoopvision.geometry.camera import Camera  # noqa: E402
from hoopvision.physics.drag_fit import entry_drag  # noqa: E402
from hoopvision.pipeline import (CalibrationError, analyze_flight, calibrate_video, choose_cutoff,  # noqa: E402
                                 detect_candidates, release_without_pose, track_ball)
from hoopvision.pose.kinematics import KP, detect_release, shooting_side, shot_kinematics  # noqa: E402
from hoopvision.vision.backboard import median_background  # noqa: E402
from hoopvision.vision.boxes import average_precision  # noqa: E402

PIPE_CONF = {"coco": 0.10, "coco_s": 0.10, "basketball": 0.25, "finetuned": 0.25}
OUT = "results/learned"


def make_shot(seed):
    """Identical to run_render_eval.one(): same rng draws in the same order."""
    rng = np.random.default_rng(seed)
    fps = 60.0
    gt = sample_shot(rng, ShooterProfile(), fps=fps)
    camA = sample_camera(rng, shooter_pos=gt.shooter_pos)
    camB = sample_camera(rng, shooter_pos=gt.shooter_pos)
    for _ in range(50):
        ang = np.degrees(np.arccos(np.clip((camA.center - C.RIM_CENTER) @ (camB.center - C.RIM_CENTER)
                                           / np.linalg.norm(camA.center - C.RIM_CENTER) / np.linalg.norm(camB.center - C.RIM_CENTER), -1, 1)))
        if ang > 40:
            break
        camB = sample_camera(rng, shooter_pos=gt.shooter_pos)
    fa, ga = render_shot(camA, gt, rng, fps)
    fb, gb = render_shot(camB, gt, rng, fps)
    return rng, fps, gt, {"A": (fa, camA, ga), "B": (fb, camB, gb)}


def gt_ball_boxes(g2, cam):
    vis = (g2["ball_uv"][:, 0] > 0) & (g2["ball_uv"][:, 0] < cam.width) & (g2["ball_uv"][:, 1] > 0) & (g2["ball_uv"][:, 1] < cam.height)
    uv, d = g2["ball_uv"], g2["ball_diam"]
    return [np.c_[uv[k:k + 1] - d[k] / 2, uv[k:k + 1] + d[k] / 2] if vis[k] else np.zeros((0, 4)) for k in range(len(uv))]


def gt_rim_box(cam):
    rim = cam.project(C.rim_points_world(64))
    return np.r_[rim.min(0), rim.max(0)]


def flight_mask(gt):
    true_entry, _ = entry_drag(np.r_[gt.release_point, gt.release_velocity])
    return (gt.times > 0) & (gt.times < true_entry.tau), true_entry


def track_metrics(uv, g2, flight):
    k = np.flatnonzero(flight)
    e = np.linalg.norm(uv[k] - g2["ball_uv"][k], axis=1)
    return {"track_err_px": float(np.nanmedian(e)) if np.isfinite(e).any() else np.nan,
            "track_cover": float(np.mean(np.isfinite(e))),
            "track_gross": float(np.nanmean(e > 10)) if np.isfinite(e).any() else np.nan}


def downstream(cam, uv, diam, times, rel, gt, flight, true_entry, rng):
    out = {}
    try:
        cut = choose_cutoff(cam, uv, diam, times, rel, 0.2)
        fit, drag, ent, p = analyze_flight(cam, uv, diam, times, rel, cutoff_time=cut, rng=rng, n_mc=300)
    except (ValueError, np.linalg.LinAlgError, RuntimeError) as ex:
        out["fit_error"] = repr(ex)
        return out
    if drag is None:
        return out
    k = np.flatnonzero(flight)
    out["err3d_true_cm"] = float(np.median(100 * np.linalg.norm(drag.position(times[k]) - gt.ball[k], axis=1)))
    if ent.reaches_rim and true_entry.reaches_rim:
        out["entry_err_cm"] = 100 * float(np.linalg.norm(ent.point[:2] - true_entry.point[:2]))
        out["angle_err_deg"] = float(ent.angle_deg - true_entry.angle_deg)
    return out


def angles_at(kps, times, t_rel, side):
    try:
        k = shot_kinematics(kps, times, t_rel, side)
        return {"elbow": k["elbow_at_release"], "knee": k["knee_at_release"]}
    except (ValueError, IndexError):
        return {"elbow": np.nan, "knee": np.nan}


# ------------------------------------------------------------------ jobs
def job_base(seed):
    import warnings
    warnings.filterwarnings("ignore")
    from hoopvision.learned.pose import PoseEstimator, select_shooter
    rng, fps, gt, views = make_shot(seed)
    est = PoseEstimator(threads=1)
    flight, true_entry = flight_mask(gt)
    t_true = -gt.times[0]  # release instant on the video clock (video starts at 0)
    rec = {"seed": seed, "views": {}}
    for name, (frames, cam_true, g2) in views.items():
        times = np.arange(len(frames)) / fps
        r = {"gt_ball": gt_ball_boxes(g2, cam_true), "gt_rim": gt_rim_box(cam_true),
             "gt_diam_med": float(np.median(g2["ball_diam"]))}
        bg = median_background(frames)
        cands = detect_candidates(frames, bg)
        r["dets_classical"] = [np.array([np.r_[d.box, d.score] for d in c]).reshape(-1, 5) for c in cands]
        uv, diam, _ = track_ball(cands, fps)
        r.update({f"classical_{k}": v for k, v in track_metrics(uv, g2, flight).items()})
        # --- pose network on every frame: shooter = person nearest the GT ball
        n_any, kp_net, conf_net = 0, np.full((len(frames), 17, 2), np.nan), np.zeros((len(frames), 17))
        prev = None
        for k, f in enumerate(frames):
            people = est(f)
            n_any += bool(people)
            p = select_shooter(people, g2["ball_uv"][k], prev)
            if p is not None:
                kp_net[k], conf_net[k], prev = p.keypoints, p.kp_conf, p.box
        r["pose_frames_any_person"] = n_any / len(frames)
        r["pose_frames_shooter"] = float(np.mean(np.isfinite(kp_net[:, KP["r_shoulder"], 0]) | np.isfinite(kp_net[:, KP["l_shoulder"], 0])))
        if name == "A" and seed % 1000 == 0:
            r["example"] = {"frame": frames[int(np.argmin(np.abs(times - t_true)))], "k": int(np.argmin(np.abs(times - t_true))),
                            "gt_kp": g2["keypoints"], "net_kp": kp_net}
        # --- release time
        d_fill = np.where(np.isfinite(diam), diam, np.nanmedian(diam))
        kp_gt_noisy = g2["keypoints"] + rng.normal(0, 2.0, g2["keypoints"].shape)
        rel_gt = detect_release(kp_gt_noisy, uv, d_fill, times)
        rel_gt = times[np.flatnonzero(np.isfinite(uv[:, 0]))[0]] if not np.isfinite(rel_gt) else rel_gt
        r["release_err_ms_gtkp"] = 1000 * (rel_gt - t_true)
        r["release_gtkp"] = float(rel_gt)
        rel_net = detect_release(kp_net, uv, d_fill, times) if np.isfinite(kp_net).any() else np.nan
        r["release_err_ms_posenet"] = 1000 * (rel_net - t_true) if np.isfinite(rel_net) else np.nan
        # --- angles at the TRUE release instant
        side_gt = shooting_side(g2["keypoints"], g2["ball_uv"])
        a_gt = angles_at(g2["keypoints"], times, t_true, side_gt)
        a_noisy = angles_at(kp_gt_noisy, times, t_true, side_gt)
        a_net = angles_at(kp_net, times, t_true, side_gt) if np.isfinite(kp_net).any() else {"elbow": np.nan, "knee": np.nan}
        for j in ("elbow", "knee"):
            r[f"{j}_gt_deg"] = a_gt[j]
            r[f"{j}_err_gtkp_noisy"] = a_noisy[j] - a_gt[j]
            r[f"{j}_err_posenet"] = a_net[j] - a_gt[j]
        # --- calibration (classical) + pose-free release
        try:
            cal, _ = calibrate_video(frames)
            cam = cal.camera
            r["calib"] = {"K": cam.K, "R": cam.R, "t": cam.t, "W": cam.width, "H": cam.height}
            r["f_err_pct"] = 100 * (cam.f / cam_true.f - 1)
            try:
                rel_pf = release_without_pose(cam, uv, diam, times)
                r["release_err_ms_posefree"] = 1000 * (rel_pf - t_true)
            except (ValueError, np.linalg.LinAlgError, RuntimeError):
                r["release_err_ms_posefree"] = np.nan
            if name == "A":
                r.update({f"classical_{k}": v for k, v in
                          downstream(cam, uv, diam, times, rel_gt, gt, flight, true_entry, rng).items()})
        except (CalibrationError, RuntimeError, np.linalg.LinAlgError, ValueError) as ex:
            r["calib_error"] = repr(ex)
        rec["views"][name] = r
    return rec


def track_and_downstream(cands, fps, g2, flight, name, b, times, gt, true_entry, rng):
    try:
        uv, diam, _ = track_ball(cands, fps)
    except RuntimeError as ex:  # too few candidates to start a track
        return {"track_error": repr(ex), "track_cover": 0.0}
    r = track_metrics(uv, g2, flight)
    k = np.flatnonzero(flight)
    dd = diam[k] / g2["ball_diam"][k] - 1
    r["diam_rel_err_med"] = float(np.nanmedian(np.abs(dd))) if np.isfinite(dd).any() else np.nan
    if name == "A" and "calib" in b and np.isfinite(uv[:, 0]).sum() > 6:
        c = b["calib"]
        cam = Camera(c["K"], c["R"], c["t"], c["W"], c["H"])
        r.update(downstream(cam, uv, diam, times, b["release_gtkp"], gt, flight, true_entry, rng))
    return r


def job_model(args):
    seed, model, base = args
    import warnings
    warnings.filterwarnings("ignore")
    from hoopvision.learned.detector import LearnedDetector
    rng, fps, gt, views = make_shot(seed)
    rng = np.random.default_rng(seed + 99)
    cmap = {"sports ball": "ball", "frisbee": "frisbee"} if model.startswith("coco") else None  # COCO often says "frisbee"
    det = LearnedDetector(model, conf=PIPE_CONF.get(model, 0.25), threads=1, class_map=cmap) if model != "classical" else None
    flight, true_entry = flight_mask(gt)
    rec = {"seed": seed, "model": model, "views": {}}
    t0 = time.time()
    for name, (frames, cam_true, g2) in views.items():
        times = np.arange(len(frames)) / fps
        b = base["views"][name]
        r = {}
        if det is not None:
            det.cache = {}
            allm = [det.detect_all(f, conf=0.01) for f in frames]
            r["dets_ball"] = [np.array([np.r_[d.box, d.score] for d in a if d.label == "ball"]).reshape(-1, 5) for a in allm]
            r["dets_rim"] = [np.array([np.r_[d.box, d.score] for d in a if d.label == "rim"]).reshape(-1, 5) for a in allm]
            r["dets_frisbee"] = [np.array([np.r_[d.box, d.score] for d in a if d.label == "frisbee"]).reshape(-1, 5) for a in allm]
        # unchanged pipeline with the learned detector (motion-gated, conf = PIPE_CONF); "classical" = colour detector
        bg = median_background(frames)
        cands = detect_candidates(frames, bg, det)
        if det is not None:
            det.cache = None
        r.update(track_and_downstream(cands, fps, g2, flight, name, b, times, gt, true_entry, rng))
        rec["views"][name] = r
    rec["seconds_per_frame"] = (time.time() - t0) / sum(len(v[0]) for v in views.values())
    return rec


def job_replay(args):
    """Re-run only the pipeline part of job_model from STORED boxes (no network), with the ball
    diameter multiplied by `scale` (box-size bias correction measured on held-out frames)."""
    seed, model, base, stored, scale = args
    import warnings
    warnings.filterwarnings("ignore")
    from hoopvision.learned.detector import boxes_to_detections, motion_gate
    rng, fps, gt, views = make_shot(seed)
    rng = np.random.default_rng(seed + 99)
    flight, true_entry = flight_mask(gt)
    rec = {"seed": seed, "model": f"{model}_sizecal", "scale": scale, "views": {}, "seconds_per_frame": np.nan}
    for name, (frames, cam_true, g2) in views.items():
        times = np.arange(len(frames)) / fps
        b = base["views"][name]
        table = {id(f): boxes_to_detections(d[:, :4], d[:, 4], ["ball"] * len(d), scale)
                 for f, d in zip(frames, stored["views"][name]["dets_ball"])}
        thr = PIPE_CONF.get(model, 0.25)

        def det(f, roi_mask=None, background=None):
            dd = [x for x in table[id(f)] if x.score >= thr]
            return motion_gate(dd, roi_mask) if roi_mask is not None else dd
        bg = median_background(frames)
        cands = detect_candidates(frames, bg, det)
        rec["views"][name] = track_and_downstream(cands, fps, g2, flight, name, b, times, gt, true_entry, rng)
    return rec


def size_calibration(model, export_dir, n_images=150):
    """Median (box short side / labelled diameter) on the export's VAL split (held-out shots,
    disjoint from the evaluation shots); returns the multiplicative correction 1 / (1 + bias)."""
    from hoopvision.learned.detector import LearnedDetector
    det = LearnedDetector(model, conf=0.05, threads=2)
    ims = sorted(glob.glob(f"{export_dir}/images/val/*.jpg"))
    ims = ims[:: max(len(ims) // n_images, 1)][:n_images]
    rat = []
    for im in ims:
        f = cv2.imread(im)
        H, W = f.shape[:2]
        with open(im.replace("/images/", "/labels/").replace(".jpg", ".txt")) as fh:
            lab = [list(map(float, r.split()[:5])) for r in fh if r.startswith("0 ")]
        if not lab:
            continue
        _, cx, cy, w, h = lab[0]
        gd, gc = min(w * W, h * H), np.array([cx * W, cy * H])
        if gd < 6 or abs(w * W - h * H) > 1:  # skip boxes clipped at the image border
            continue
        bb = [d for d in det.detect_all(f) if d.label == "ball" and np.linalg.norm(d.center - gc) < 0.25 * gd]
        if bb:
            rat.append(min(bb[0].box[2] - bb[0].box[0], bb[0].box[3] - bb[0].box[1]) / gd - 1)
    rat = np.array(rat)
    return {"model": model, "n": int(len(rat)), "median_bias": float(np.median(rat)),
            "iqr": [float(np.percentile(rat, 25)), float(np.percentile(rat, 75))], "size_scale": float(1 / (1 + np.median(rat)))}


# ------------------------------------------------------------------ report
def pooled_ap(dets, gts, center=None):
    D = [(d[:, :4], d[:, 4]) for d in dets]
    return average_precision(D, gts, 0.5, center_dist=center)


def report(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    base = {r["seed"]: r for r in pickle.load(open(f"{out}/records_base.pkl", "rb"))}
    models = {}
    for p in sorted(glob.glob(f"{out}/records_*.pkl")):
        m = os.path.basename(p)[8:-4]
        if m != "base":
            models[m] = {r["seed"]: r for r in pickle.load(open(p, "rb"))}
    classical_extra = models.pop("classical", None)
    seeds = sorted(base)
    views = [(s, v) for s in seeds for v in ("A", "B")]
    gts = [g for s, v in views for g in base[s]["views"][v]["gt_ball"]]
    ctr = 0.25 * float(np.median([base[s]["views"][v]["gt_diam_med"] for s, v in views]))
    rows, curves = [], {}

    def per_view_ap(get, center=None):
        aps = []
        for s, v in views:
            g = base[s]["views"][v]["gt_ball"]
            aps.append(pooled_ap(get(s, v), g, ctr if center else None)["ap"])
        return np.array(aps)

    dets_by = {"classical (colour+motion)": lambda s, v: base[s]["views"][v]["dets_classical"]}
    nice = {"coco": "COCO YOLOv8n, 'sports ball' (cls 32)", "coco_s": "COCO YOLOv8s, 'sports ball'",
            "basketball": "3rd-party basketball YOLOv8 (avishah3)", "finetuned": "ours: YOLOv8n COCO -> synthetic fine-tune"}
    nice.update({f"{k}_sizecal": f"{v} + size correction" for k, v in list(nice.items())})
    for m in models:
        if "dets_ball" in next(iter(models[m].values()))["views"]["A"]:
            dets_by[nice.get(m, m)] = (lambda mm: lambda s, v: models[mm][s]["views"][v]["dets_ball"])(m)
        if "dets_frisbee" in next(iter(models[m].values()))["views"]["A"]:
            dets_by[nice.get(m, m).replace("'sports ball' (cls 32)", "'sports ball' or 'frisbee' (post hoc)")] = \
                (lambda mm: lambda s, v: [np.vstack([a, b_]) for a, b_ in zip(models[mm][s]["views"][v]["dets_ball"],
                                                                                 models[mm][s]["views"][v]["dets_frisbee"])])(m)
    for lab, get in dets_by.items():
        allD = [d for s, v in views for d in get(s, v)]
        a50, ac = pooled_ap(allD, gts), pooled_ap(allD, gts, ctr)
        curves[lab] = (a50, ac)
        pv50, pvc = per_view_ap(get), per_view_ap(get, True)
        rows.append((lab, a50["ap"], ac["ap"], np.median(pv50), np.median(pvc)))
    # box short side vs GT diameter for the top detection matched to the GT ball (centre criterion)
    size_rows = []
    for lab, get in dets_by.items():
        rr = []
        for s_, v in views:
            for d, g in zip(get(s_, v), base[s_]["views"][v]["gt_ball"]):
                if not len(d) or not len(g):
                    continue
                d = d[np.argsort(-d[:, 4])]
                c = 0.5 * (d[:, :2] + d[:, 2:4])
                gc = 0.5 * (g[0, :2] + g[0, 2:])
                j = np.flatnonzero(np.linalg.norm(c - gc, axis=1) <= ctr)
                if len(j):
                    b = d[j[0]]
                    rr.append(min(b[2] - b[0], b[3] - b[1]) / (g[0, 2] - g[0, 0]) - 1)
        rr = np.array(rr)
        if len(rr):
            size_rows.append((lab, len(rr), np.median(rr), np.percentile(rr, 25), np.percentile(rr, 75)))
    # rim AP
    rim_rows = []
    for m in models:
        if "dets_rim" in models[m][seeds[0]]["views"]["A"] and \
                any(len(d) for s, v in views for d in models[m][s]["views"][v]["dets_rim"]):
            D = [d for s, v in views for d in models[m][s]["views"][v]["dets_rim"]]
            G = [base[s]["views"][v]["gt_rim"][None] for s, v in views for _ in models[m][s]["views"][v]["dets_rim"]]
            rw = float(np.median([base[s]["views"][v]["gt_rim"][2] - base[s]["views"][v]["gt_rim"][0] for s, v in views]))
            rim_rows.append((nice.get(m, m), pooled_ap(D, G)["ap"], pooled_ap(D, G, 0.5 * rw)["ap"]))

    def col(src, key, vs=("A", "B")):
        return np.array([src[s]["views"][v].get(key, np.nan) for s in seeds for v in vs if v in src[s]["views"]], float)

    def fmt(x, p=1):
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        return f"{np.median(x):.{p}f}" if len(x) else "n/a"

    def fmt_abs(x, p=1):
        return fmt(np.abs(np.asarray(x, float)), p)

    # downstream table
    down = [("classical (colour+motion)", col(base, "classical_track_err_px"), col(base, "classical_track_gross"),
             col(base, "classical_track_cover"),
             col(classical_extra, "diam_rel_err_med") if classical_extra else np.full(1, np.nan), col(base, "classical_entry_err_cm", ("A",)),
             col(base, "classical_err3d_true_cm", ("A",)), np.isfinite(col(base, "classical_entry_err_cm", ("A",))).sum())]
    for m in models:
        down.append((nice.get(m, m), col(models[m], "track_err_px"), col(models[m], "track_gross"), col(models[m], "track_cover"),
                     col(models[m], "diam_rel_err_med"), col(models[m], "entry_err_cm", ("A",)), col(models[m], "err3d_true_cm", ("A",)),
                     np.isfinite(col(models[m], "entry_err_cm", ("A",))).sum()))
    spf = {m: np.mean([r["seconds_per_frame"] for r in models[m].values()]) for m in models if not m.endswith("_sizecal")}

    n_views = len(views)
    rel_gt, rel_net, rel_pf = col(base, "release_err_ms_gtkp"), col(base, "release_err_ms_posenet"), col(base, "release_err_ms_posefree")
    any_p, shooter_p = col(base, "pose_frames_any_person"), col(base, "pose_frames_shooter")

    md = [f"# Learned components: evaluation on rendered synthetic video\n",
          f"{len(seeds)} shots x 2 phones ({n_views} views, {len(gts)} frames, "
          f"{sum(len(g) for g in gts)} frames with the ball in view), 1280x720 @ 60 fps; same shots as "
          f"`scripts/run_render_eval.py` (seed 7000+i).  Centre criterion: centre within 0.25 x median GT "
          f"diameter = {ctr:.1f} px.\n",
          "## Ball detection\n",
          "| detector | AP@IoU0.5 (pooled) | AP@centre (pooled) | AP@0.5 median/view | AP@centre median/view |",
          "|---|---|---|---|---|"]
    md += [f"| {lab} | {a:.3f} | {c:.3f} | {pa:.3f} | {pc:.3f} |" for lab, a, c, pa, pc in rows]
    if rim_rows:
        md += ["", "| detector | rim AP@IoU0.5 (pooled) | rim AP@centre < 0.5 x rim width |", "|---|---|---|"] + \
            [f"| {lab} | {a:.3f} | {c:.3f} |" for lab, a, c in rim_rows]
    md += ["", "Box short side / GT diameter - 1, for the best detection within the centre criterion "
           "(this is the apparent-size cue Z = f D / d; a relative bias b gives a depth bias of about -b):", "",
           "| detector | n | median | IQR |", "|---|---|---|---|"]
    md += [f"| {lab} | {n} | {100 * m_:+.1f} % | [{100 * a_:+.1f}, {100 * b_:+.1f}] % |" for lab, n, m_, a_, b_ in size_rows]
    md += ["", "CPU inference time per 1280x720 frame (1 thread, incl. pre/post-processing): " +
           ", ".join(f"{nice.get(m, m)} {1000 * t:.0f} ms" for m, t in spf.items()), "",
           "## The detector inside the unchanged pipeline\n",
           "Classical calibration and GT-keypoint release from the base job; only the ball candidates change "
           "(learned boxes are motion-gated like the classical ones).  Track/size errors pooled over both phones; "
           "entry and 3-D errors on phone A (prediction 0.2 s before the rim).\n",
           "| detector | track err px (median) | gross > 10 px | flight coverage | diameter rel. err | entry-point err cm | 3-D err cm | n entry |",
           "|---|---|---|---|---|---|---|---|"]
    md += [f"| {lab} | {fmt(te, 2)} | {fmt(tg, 3)} | {fmt(tc, 3)} | {fmt(dr, 3)} | {fmt(ee)} | {fmt(e3)} | {n} |"
           for lab, te, tg, tc, dr, ee, e3, n in down]
    from scipy.stats import wilcoxon
    e_cl = col(base, "classical_entry_err_cm", ("A",))
    md += ["", "Paired comparison of the phone-A entry-point error with the classical detector (same shots; "
           "Wilcoxon signed-rank).  Means are given because medians of 12 hide outliers:", "",
           "| detector | mean entry err cm | shots better than classical | Wilcoxon p |", "|---|---|---|---|",
           f"| classical (colour+motion) | {np.nanmean(e_cl):.1f} | - | - |"]
    for m in models:
        e = col(models[m], "entry_err_cm", ("A",))
        ok = np.isfinite(e) & np.isfinite(e_cl)
        if ok.sum() >= 5:
            md.append(f"| {nice.get(m, m)} | {np.nanmean(e[ok]):.1f} | {(e[ok] < e_cl[ok]).sum()}/{ok.sum()} | "
                      f"{wilcoxon(e[ok], e_cl[ok]).pvalue:.3f} |")
    md += ["", "## 2-D pose network (YOLOv8n-pose, COCO-keypoints) and release time\n",
           f"* frames where the pose net finds ANY person: median {fmt(any_p, 3)} (max {np.nanmax(any_p):.3f}); "
           f"frames with a shooter selected: median {fmt(shooter_p, 3)}",
           "",
           "| release estimate | n views | |error| median (ms) | |error| mean (ms) |",
           "|---|---|---|---|",
           f"| GT 2-D keypoints + 2 px noise (baseline) | {np.isfinite(rel_gt).sum()} | {fmt_abs(rel_gt)} | {np.nanmean(np.abs(rel_gt)):.1f} |",
           f"| pose network keypoints | {np.isfinite(rel_net).sum()} | {fmt_abs(rel_net)} | "
           f"{(f'{np.nanmean(np.abs(rel_net)):.1f}' if np.isfinite(rel_net).any() else 'n/a')} |",
           f"| pose-free (size-height + backward drag extrapolation) | {np.isfinite(rel_pf).sum()} | {fmt_abs(rel_pf)} | "
           f"{(f'{np.nanmean(np.abs(rel_pf)):.1f}' if np.isfinite(rel_pf).any() else 'n/a')} |",
           "", "| joint angle at true release | GT 2-D angle (median) | |err| GT kp + 2 px noise | |err| pose network |",
           "|---|---|---|---|"]
    for j in ("elbow", "knee"):
        md.append(f"| {j} | {fmt(col(base, f'{j}_gt_deg'))} deg | {fmt_abs(col(base, f'{j}_err_gtkp_noisy'))} deg | "
                  f"{fmt_abs(col(base, f'{j}_err_posenet'))} deg (n={np.isfinite(col(base, f'{j}_err_posenet')).sum()}) |")
    with open(f"{out}/eval_synthetic.md", "w") as fh:
        fh.write("\n".join(md) + "\n")
    summary = {"ball_ap": {lab: {"ap50": a, "ap_center": c, "ap50_med_view": pa, "ap_center_med_view": pc} for lab, a, c, pa, pc in rows},
               "size_bias": {lab: {"n": n, "median": m_, "q25": a_, "q75": b_} for lab, n, m_, a_, b_ in size_rows},
               "rim_ap": {lab: {"ap50": a, "ap_center": c} for lab, a, c in rim_rows}, "seconds_per_frame": spf,
               "release_ms_abs_median": {"gtkp": fmt_abs(rel_gt), "posenet": fmt_abs(rel_net), "posefree": fmt_abs(rel_pf)},
               "pose_any_person_median": fmt(any_p, 3)}
    with open(f"{out}/eval_synthetic.json", "w") as fh:
        json.dump(summary, fh, indent=1, default=str)
    print("\n".join(md))

    # ---- figures: PR curves
    os.makedirs(f"{out}/figures", exist_ok=True)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, i, title in ((axs[0], 0, "ball, IoU >= 0.5"), (axs[1], 1, f"ball, centre within {ctr:.1f} px")):
        for lab, cv in curves.items():
            r = cv[i]
            if len(r["recall"]):
                ax.plot(r["recall"], np.maximum.accumulate(r["precision"][::-1])[::-1], lw=2, label=f"{lab} (AP {r['ap']:.2f})")
        ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        ax.set_title(title); ax.grid(alpha=0.3)
    axs[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout(); fig.savefig(f"{out}/figures/pr_curves_synthetic.png", dpi=130); plt.close(fig)
    # ---- example detections + pose on synthetic
    ex_seed = seeds[0]
    ex = base[ex_seed]["views"]["A"].get("example")
    if ex is not None:
        import cv2
        from hoopvision.learned.pose import draw_pose
        _, fps, gt, vw = make_shot(ex_seed)
        frames = vw["A"][0]
        k = ex["k"] + 12
        img = frames[k].copy()
        cols = {"classical (colour+motion)": (255, 255, 255)}
        palette = [(0, 200, 255), (255, 120, 0), (0, 220, 0), (255, 0, 255)]
        for i, m in enumerate(models):
            cols[nice.get(m, m)] = palette[i % len(palette)]
        y = 24
        for lab, get in dets_by.items():
            d = get(ex_seed, "A")[k]
            d = d[d[:, 4] >= (0.25 if "classical" in lab else PIPE_CONF.get(next((m for m in models if nice.get(m, m) == lab), ""), 0.25))]
            for b in d[:3]:
                cv2.rectangle(img, tuple(np.round(b[:2]).astype(int)), tuple(np.round(b[2:4]).astype(int)), cols.get(lab, (200, 200, 200)), 1)
            cv2.putText(img, f"{lab}: {len(d)} box(es)", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, cols.get(lab, (200, 200, 200)), 1, cv2.LINE_AA)
            y += 20
        g = base[ex_seed]["views"]["A"]["gt_ball"][k]
        if len(g):
            cv2.rectangle(img, tuple(np.round(g[0, :2]).astype(int)), tuple(np.round(g[0, 2:]).astype(int)), (0, 0, 255), 1)
            cv2.putText(img, "GT (red)", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
        if len(g):  # 5x zoom inset around the ball
            c = np.round(0.5 * (g[0, :2] + g[0, 2:])).astype(int)
            hw = 24
            y0, x0 = max(c[1] - hw, 0), max(c[0] - hw, 0)
            crop = img[y0:y0 + 2 * hw, x0:x0 + 2 * hw]
            z = cv2.resize(crop, None, fx=5, fy=5, interpolation=cv2.INTER_NEAREST)
            img[img.shape[0] - z.shape[0] - 10:img.shape[0] - 10, img.shape[1] - z.shape[1] - 10:img.shape[1] - 10] = z
            cv2.putText(img, "5x zoom on the ball", (img.shape[1] - z.shape[1] - 10, img.shape[0] - z.shape[0] - 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(f"{out}/figures/detections_synthetic.png", img)
        k0 = ex["k"]
        img = draw_pose(frames[k0], ex["gt_kp"][k0], (0, 255, 0))
        if np.isfinite(ex["net_kp"][k0]).any():
            img = draw_pose(img, ex["net_kp"][k0], (255, 0, 255))
        cv2.putText(img, "GT skeleton (green); pose-net (magenta): " +
                    ("found" if np.isfinite(ex["net_kp"][k0]).any() else "NO person detected"),
                    (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(f"{out}/figures/pose_synthetic.png", img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", default="base", help="base | coco | coco_s | basketball | finetuned")
    ap.add_argument("--shots", type=int, default=12)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--replay", default=None, help="model whose stored boxes are replayed with a size correction")
    ap.add_argument("--sizecal", default=None, help="model to size-calibrate on the export val split")
    ap.add_argument("--export", default="data/learned_data/yolo_synth")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.report:
        report(a.out)
        return
    if a.sizecal:
        cal = size_calibration(a.sizecal, a.export)
        path = f"{a.out}/size_calibration.json"
        allc = json.load(open(path)) if os.path.exists(path) else {}
        allc[a.sizecal] = cal
        json.dump(allc, open(path, "w"), indent=1)
        print(cal)
        return
    seeds = [a.seed * 1000 + i for i in range(a.shots)]
    t0 = time.time()
    with Pool(min(a.workers, 2)) as pool:
        if a.replay:
            base = {r["seed"]: r for r in pickle.load(open(f"{a.out}/records_base.pkl", "rb"))}
            stored = {r["seed"]: r for r in pickle.load(open(f"{a.out}/records_{a.replay}.pkl", "rb"))}
            scale = json.load(open(f"{a.out}/size_calibration.json"))[a.replay]["size_scale"]
            slim = {s: {"views": {v: {k: base[s]["views"][v].get(k) for k in ("calib", "release_gtkp") if k in base[s]["views"][v]}
                                  for v in "AB"}} for s in seeds}
            res = pool.map(job_replay, [(s, a.replay, slim[s], stored[s], scale) for s in seeds], chunksize=1)
            a.job = f"{a.replay}_sizecal"
        elif a.job == "base":
            res = pool.map(job_base, seeds, chunksize=1)
        else:
            base = {r["seed"]: r for r in pickle.load(open(f"{a.out}/records_base.pkl", "rb"))}
            slim = {s: {"views": {v: {k: base[s]["views"][v].get(k) for k in ("calib", "release_gtkp") if k in base[s]["views"][v]}
                                  for v in "AB"}} for s in seeds}
            res = pool.map(job_model, [(s, a.job, slim[s]) for s in seeds], chunksize=1)
    with open(f"{a.out}/records_{a.job}.pkl", "wb") as fh:
        pickle.dump(res, fh)
    print(f"job {a.job}: {len(res)} shots in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
