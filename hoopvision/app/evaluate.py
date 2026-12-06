r"""Score an analysed session against a synthetic ground-truth JSON (scripts/make_session_video.py).

Matching: a detected shot matches a ground-truth shot when the GT release frame
lies inside the detected window and within ``tol_s`` of the estimated release.
The assignment is greedy one-to-one, nearest release first.  Then:
    recall    = matched GT shots / GT shots
    precision = matched detections / detections
Per matched shot we report signed errors (estimate - truth) of the release,
entry and outcome quantities.  The truth entry uses the drag ODE from the true
release state, ignoring collisions.  That is what the app estimates.
"""
from __future__ import annotations

import json

import numpy as np

from .shots import ShotRecord

METRICS = [("release_height", 100, "cm"), ("release_speed", 1, "m/s"), ("release_angle", 1, "deg"),
           ("entry_angle", 1, "deg"), ("depth_err", 100, "cm"), ("lateral_err", 100, "cm"),
           ("apex", 100, "cm"), ("shot_distance", 100, "cm")]


def match_shots(shots: list[ShotRecord], gt_shots: list[dict], fps: float, tol_s: float = 0.5):
    pairs = []
    for i, s in enumerate(shots):
        for j, g in enumerate(gt_shots):
            if not (s.start_frame <= g["release_frame"] < s.stop_frame):
                continue
            t_est = s.release_time if np.isfinite(s.release_time) else s.start_frame / fps
            dt = abs(t_est - g["release_time_s"])
            if dt <= tol_s:
                pairs.append((dt, i, j))
    pairs.sort()
    used_i, used_j, out = set(), set(), []
    for dt, i, j in pairs:
        if i in used_i or j in used_j:
            continue
        used_i.add(i)
        used_j.add(j)
        out.append((i, j))
    return sorted(out, key=lambda p: p[1])


def evaluate(shots: list[ShotRecord], gt: dict) -> dict:
    fps = gt["fps"]
    G = gt["shots"]
    pairs = match_shots(shots, G, fps)
    rep: dict = {"n_gt": len(G), "n_detected": len(shots), "n_matched": len(pairs),
                 "recall": len(pairs) / max(len(G), 1), "precision": len(pairs) / max(len(shots), 1)}
    per_shot = []
    for i, j in pairs:
        s, g = shots[i], G[j]
        row = {"gt_index": j, "det_index": i, "ok": s.ok, "gt_made": g["made"], "outcome": s.outcome,
               "outcome_method": s.outcome_method, "p_make": s.p_make, "rim_hits": g["rim_hits"],
               "release_time_err_ms": 1000 * (s.release_time - g["release_time_s"]),
               "pos_err_cm": 100 * float(np.hypot(s.release_x - g["release_point"][0],
                                                  s.release_y - g["release_point"][1]))}
        for key, scale, _ in METRICS:
            truth = float(np.hypot(*g["release_point"][:2])) if key == "shot_distance" else g[key]
            row[f"{key}_err"] = scale * (getattr(s, key) - truth)
        per_shot.append(row)
    rep["per_shot"] = per_shot
    lab = [r for r in per_shot if r["outcome"] in ("made", "missed")]
    rep["outcome_labelled"] = len(lab)
    rep["outcome_unknown"] = sum(r["outcome"] == "unknown" for r in per_shot)
    rep["outcome_accuracy"] = (float(np.mean([(r["outcome"] == "made") == r["gt_made"] for r in lab]))
                               if lab else np.nan)
    rep["outcome_confusion"] = {
        "made_as_made": sum(r["gt_made"] and r["outcome"] == "made" for r in lab),
        "made_as_missed": sum(r["gt_made"] and r["outcome"] == "missed" for r in lab),
        "missed_as_made": sum((not r["gt_made"]) and r["outcome"] == "made" for r in lab),
        "missed_as_missed": sum((not r["gt_made"]) and r["outcome"] == "missed" for r in lab)}
    pm = np.array([r["p_make"] for r in per_shot], float)
    y = np.array([r["gt_made"] for r in per_shot], float)
    m = np.isfinite(pm)
    rep["p_make_brier"] = float(np.mean((pm[m] - y[m]) ** 2)) if m.any() else np.nan
    summ = {}
    for key, _, unit in METRICS + [("release_time", 1, "ms"), ("pos", 1, "cm")]:
        e = np.array([r.get(f"{key}_err", r.get(f"{key}_err_ms", r.get(f"{key}_err_cm"))) for r in per_shot], float)
        e = e[np.isfinite(e)]
        if len(e):
            summ[key] = {"unit": unit, "median_abs": float(np.median(np.abs(e))), "mean": float(e.mean()),
                         "rmse": float(np.sqrt(np.mean(e ** 2))), "n": int(len(e))}
    rep["errors"] = summ
    rep["runtime_per_shot_s"] = float(np.mean([s.runtime_s for s in shots])) if shots else np.nan
    return rep


def format_report(rep: dict) -> str:
    lines = [f"segmentation: recall {rep['recall']:.2f} ({rep['n_matched']}/{rep['n_gt']}), "
             f"precision {rep['precision']:.2f} ({rep['n_matched']}/{rep['n_detected']})",
             f"outcome label accuracy {rep['outcome_accuracy']:.2f} on {rep['outcome_labelled']} labelled "
             f"({rep['outcome_unknown']} unknown); confusion {rep['outcome_confusion']}",
             f"pre-rim P(make) Brier {rep['p_make_brier']:.3f}",
             f"analysis runtime {rep['runtime_per_shot_s']:.1f} s/shot", "metric errors (estimate - truth):"]
    for k, v in rep["errors"].items():
        lines.append(f"  {k:15s} median |err| {v['median_abs']:7.2f} {v['unit']:4s} mean {v['mean']:+7.2f}  "
                     f"rmse {v['rmse']:7.2f}  (n={v['n']})")
    return "\n".join(lines)


def load_gt(path: str) -> dict:
    with open(path) as fh:
        return json.load(fh)
