#!/usr/bin/env python
"""Aggregate the real-video results: per-shot table, accuracy/AUC, |g| check, variant sensitivity,
outcome-labeller ablation.  Writes results/real_video/summary.json and prints markdown tables.

    python scripts/real_video_report.py
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hoopvision.app.outcome import RimImage, associate_after, passage_evidence  # noqa: E402
from hoopvision.physics.release import propagate_drag  # noqa: E402

D = "results/real_video"


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return np.nan
    return float(np.mean((pos[:, None] > neg[None]) + 0.5 * (pos[:, None] == neg[None])))


def auc_ci(score, y, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    score, y = np.asarray(score, float), np.asarray(y, bool)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].all() or (~y[i]).all():
            continue
        out.append(auc(score[i][y[i]], score[i][~y[i]]))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def loo_threshold_acc(score, y):
    """Leave-one-out: pick the accuracy-maximising threshold on the other shots, apply to the held-out one."""
    score, y = np.asarray(score, float), np.asarray(y, bool)
    hits = []
    for i in range(len(y)):
        m = np.ones(len(y), bool)
        m[i] = False
        cand = np.unique(np.r_[score[m], -np.inf, np.inf])
        thr = [0.5 * (a + b) for a, b in zip(cand[:-1], cand[1:])]
        acc = [np.mean((score[m] > t) == y[m]) for t in thr]
        t = thr[int(np.argmax(acc))]
        hits.append((score[i] > t) == y[i])
    return float(np.mean(hits))


def image_passage_only(r):
    """Outcome from the image passage tests (a)-(c) only, i.e. without the size-depth test (d)."""
    cam, times = r["cam"], r["times"]
    t_post = r["t_post"] if np.isfinite(r["t_post"]) else r["t_cross"]
    if not np.isfinite(t_post):
        return None
    uv0 = cam.project(propagate_drag(r["theta"], r["t_ref"], [t_post - 0.12])[0])[0]
    k0 = int(np.clip(np.searchsorted(times, t_post - 0.12), 0, len(times) - 1))
    uv, dd = associate_after(r["cands"], times, k0, uv0, float(np.nanmedian(r["diam"])))
    ok, det = passage_evidence(uv, dd, RimImage.from_camera(cam), cam, k0, 1.0, depth_tol=1e3)
    return ok, det


def main():
    warnings.filterwarnings("ignore")
    main_rows = json.load(open(os.path.join(D, "per_shot_pose.json")))
    var_rows = json.load(open(os.path.join(D, "per_shot_variants.json")))
    R = pickle.load(open(os.path.join(D, "shots_W170_pose.pkl"), "rb"))
    summ = {"n_shots": len(main_rows)}
    rows = [r for r in main_rows if r["ok"]]
    y = np.array([r["truth"] == "make" for r in rows])
    p = np.array([r["p_make"] for r in rows])
    off = np.array([r["entry_offset"] for r in rows])
    summ["n_ok"] = len(rows)
    summ["n_make"], summ["n_miss"] = int(y.sum()), int((~y).sum())
    summ["auc_p"] = auc(p[y], p[~y])
    summ["auc_p_ci"] = auc_ci(p, y)
    summ["auc_neg_offset"] = auc(-off[y], -off[~y])
    summ["auc_neg_offset_ci"] = auc_ci(-off, y)
    summ["acc_p05"] = float(np.mean((p >= 0.5) == y))
    summ["acc_loo_threshold_p"] = loo_threshold_acc(p, y)
    summ["acc_loo_threshold_offset"] = loo_threshold_acc(-off, y)
    summ["acc_majority"] = float(max(y.mean(), 1 - y.mean()))
    app = np.array([r["outcome"] == "made" for r in rows])
    summ["app_label_acc"] = float(np.mean(app == y))
    summ["app_label_confusion"] = {"make->made": int((app & y).sum()), "make->missed": int((~app & y).sum()),
                                   "miss->made": int((app & ~y).sum()), "miss->missed": int((~app & ~y).sum())}
    abl = {}
    for r in R:
        if r["ok"]:
            o = image_passage_only(r)
            abl[f"{r['clip']}#{r['shot']}"] = None if o is None else bool(o[0])
    a = np.array([abl[f"{r['clip']}#{r['shot']}"] is True for r in rows])
    summ["image_passage_only_acc"] = float(np.mean(a == y))
    summ["image_passage_only_confusion"] = {"make->made": int((a & y).sum()), "make->missed": int((~a & y).sum()),
                                            "miss->made": int((a & ~y).sum()), "miss->missed": int((~a & ~y).sum())}
    g = np.array([r["g_free"] for r in rows])
    summ["g_free"] = {"median": float(np.median(g)), "iqr": np.percentile(g, [25, 75]).tolist(),
                      "mean": float(g.mean()), "sd": float(g.std(ddof=1))}
    summ["g_free_excl_A1_3"] = float(np.median([r["g_free"] for r in rows if not (r["clip"] == "A1" and r["shot"] == 3)]))
    summ["a_tilt_median_deg"] = float(np.median([r["a_tilt_deg"] for r in rows]))
    summ["scale_ratio_median"] = float(np.median([r["scale_ratio"] for r in rows]))
    summ["reproj_rmse_median"] = float(np.median([r["reproj_rmse"] for r in rows]))
    ph = [r for r in rows if r.get("pose_release_height") is not None]
    summ["n_pose_release"] = len(ph)
    for k in ("release_height", "release_speed", "release_angle", "shot_distance"):
        v = np.array([r["pose_" + k] for r in ph])
        summ["pose_" + k] = {"median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())}
    summ["entry_angle_median"] = float(np.median([r["entry_angle"] for r in rows]))
    summ["offset_median_make"] = float(np.median(off[y]))
    summ["offset_median_miss"] = float(np.median(off[~y]))
    summ["pred_lead_median_s"] = float(np.nanmedian([r["pred_lead_s"] for r in rows if r["pred_lead_s"] is not None]))
    # variant sensitivity
    sens = {}
    for v in sorted({r["variant"] for r in var_rows}):
        vr = [r for r in var_rows if r["variant"] == v and r["ok"]]
        yy = np.array([r["truth"] == "make" for r in vr])
        pp = np.array([r["p_make"] for r in vr])
        oo = np.array([r["entry_offset"] for r in vr])
        sens[v] = {"n": len(vr), "auc_p": auc(pp[yy], pp[~yy]), "auc_neg_offset": auc(-oo[yy], -oo[~yy]),
                   "g_median": float(np.median([r["g_free"] for r in vr])),
                   "offset_med_make": float(np.median(oo[yy])), "offset_med_miss": float(np.median(oo[~yy])),
                   "entry_angle_med": float(np.median([r["entry_angle"] for r in vr])),
                   "app_release_speed_med": float(np.median([r["release_speed"] for r in vr])),
                   "shot_distance_med": float(np.median([r["shot_distance"] for r in vr]))}
    # per-shot spread across variants (focal +-10 %, layout)
    spread = {}
    for key in ("entry_angle", "entry_offset", "release_speed", "shot_distance"):
        d = []
        for r in rows:
            vals = [x[key] for x in var_rows if x["clip"] == r["clip"] and x["shot"] == r["shot"] and x["ok"]
                    and x["variant"] in ("f26", "f26m10", "f26p10")]
            if len(vals) == 3:
                d.append(max(vals) - min(vals))
        spread[key] = float(np.median(d))
    summ["sensitivity"] = sens
    summ["focal_pm10_median_range"] = spread
    summ["outcome_ablation_per_shot"] = abl
    with open(os.path.join(D, "summary.json"), "w") as fh:
        json.dump(summ, fh, indent=1)
    # ---- markdown
    print("| shot | truth | release h / v / angle (pose) | dist | entry angle | entry offset (depth, lat) | "
          "P(make) [lead] | pred | app label | img-passage only | abs g | tilt | arc rmse |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        rel = (f"{r['pose_release_height']:.2f} m / {r['pose_release_speed']:.1f} / {r['pose_release_angle']:.0f}°"
               if r.get("pose_release_height") is not None else "n/a (pose failed)")
        dist = r.get("pose_shot_distance") or r["shot_distance"]
        ab = abl.get(f"{r['clip']}#{r['shot']}")
        print(f"| {r['clip']}#{r['shot']} | {r['truth']} | {rel} | {dist:.1f} m | {r['entry_angle']:.1f}° | "
              f"{100 * r['entry_offset']:.0f} cm ({100 * r['depth_err']:+.0f}, {100 * r['lateral_err']:+.0f}) | "
              f"{r['p_make']:.2f} [{r['pred_lead_s']:.2f} s] | {'make' if r['p_make'] >= 0.5 else 'miss'} | "
              f"{r['outcome']} | {'made' if ab else 'missed'} | {r['g_free']:.2f} | {r['a_tilt_deg']:.0f}° | "
              f"{r['reproj_rmse']:.2f} px |")
    print(json.dumps({k: v for k, v in summ.items() if k not in ("outcome_ablation_per_shot",)}, indent=1))


if __name__ == "__main__":
    main()
