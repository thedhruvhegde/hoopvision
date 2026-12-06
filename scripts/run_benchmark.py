#!/usr/bin/env python3
"""Large-sample synthetic benchmark: 3-D accuracy, ablations, make/miss prediction.

    python scripts/run_benchmark.py --sessions 12 --shots 20 --workers 4 --out results/benchmark

Each session = one tripod placement + one shooter profile + one noise level.
Cameras are calibrated causally (keypoints/rim/focal prior; bundle adjustment on
the session's first calibration shots), then every evaluated shot is predicted
from frames ending `horizon` seconds before the ball reaches the rim.

Outputs: records.json, report.md (tables), and figures/*.png.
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
from hoopvision.evaluation import evaluate_shot, make_sessions, session_cameras  # noqa: E402
from hoopvision.learning.logistic import LogisticRegression, likelihood_ratio_test  # noqa: E402
from hoopvision.learning.metrics import bootstrap_ci, delong_test, murphy_decomposition, roc_auc, summarize  # noqa: E402

VARIANTS = ("full", "full_ba", "no_drag", "no_gravity", "no_size", "no_refine")


def run_session(args):
    sid, seed, n_shots, horizon, n_calib = args
    import warnings
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(seed)
    sess = make_sessions(1, rng)[0]
    sess.sid = sid
    cams = session_cameras(sess, rng, n_calib_shots=n_calib)
    calib_err = {k: {"f_err_pct": float(100 * (c.f / sess.camera.f - 1)),
                     "center_err_cm": float(100 * np.linalg.norm(c.center - sess.camera.center))}
                 for k, c in cams.items()}
    recs = []
    for _ in range(n_shots):
        r = evaluate_shot(sess, rng, cams, VARIANTS, horizon=horizon)
        recs.append({"sid": sid, "made": bool(r.made), "swish": bool(r.swish), "distance": r.distance,
                     "true_entry": r.true_entry.as_features() | {"reaches": r.true_entry.reaches_rim},
                     "est": r.est})
    return {"sid": sid, "calib": calib_err, "records": recs,
            "camera_distance": float(np.linalg.norm(sess.camera.center - C.RIM_CENTER))}


# ---------------------------------------------------------------- analysis
def agg(vals):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], float)
    if len(v) == 0:
        return "n/a"
    return f"{np.median(v):.2f} [{np.percentile(v, 25):.2f}, {np.percentile(v, 75):.2f}]"


def accuracy_table(recs):
    lines = ["| variant | n ok | 3-D pos. err (cm), median [IQR] | |entry-point err| (cm) | |entry-angle err| (deg) | fail |",
             "|---|---|---|---|---|---|"]
    for v in VARIANTS:
        ok = [r["est"][v] for r in recs if v in r["est"] and "error" not in r["est"][v]]
        fail = sum(1 for r in recs if v in r["est"] and "error" in r["est"][v])
        lines.append(f"| {v} | {len(ok)} | {agg([o['pos_err_cm_med'] for o in ok])} | "
                     f"{agg([o.get('entry_pt_err_cm') for o in ok])} | {agg([abs(o['angle_err']) if 'angle_err' in o else None for o in ok])} | {fail} |")
    return "\n".join(lines)


FEATS = ["entry_angle", "entry_offset", "depth_err", "lateral_err", "entry_speed", "clearance"]


def learning_study(recs, variant="full"):
    rows = []
    for r in recs:
        e = r["est"].get(variant, {})
        if "feats" not in e:
            continue
        f = e["feats"]
        x = [f[k] for k in FEATS]
        if not np.all(np.isfinite(x)):
            continue
        rows.append((r["sid"], int(r["made"]), e["shot_distance"], e["p_make"], x))
    sid = np.array([r[0] for r in rows])
    y = np.array([r[1] for r in rows])
    dist = np.array([[r[2]] for r in rows])
    pphys = np.array([r[3] for r in rows])
    X = np.array([r[4] for r in rows])
    off = X[:, FEATS.index("entry_offset")]
    disc = (off < C.RIM_RADIUS - C.BALL_RADIUS).astype(float)
    # Leave-one-session-out predictions
    p_lr, p_loc, p_both = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
    Xb = np.column_stack([X, X[:, 1] ** 2, X[:, 2] ** 2, X[:, 3] ** 2, np.log(np.clip(pphys, 1e-3, 1))])
    for g in np.unique(sid):
        tr, te = sid != g, sid == g
        p_lr[te] = LogisticRegression(lam=1.0).fit(Xb[tr], y[tr]).predict_proba(Xb[te])
        p_loc[te] = LogisticRegression(lam=1.0).fit(dist[tr], y[tr]).predict_proba(dist[te])
        p_both[te] = LogisticRegression(lam=1.0).fit(np.column_stack([dist, Xb])[tr], y[tr]).predict_proba(
            np.column_stack([dist, Xb])[te])
    models = {"physics rule (disc)": disc, "physics P(make) (Monte-Carlo)": pphys,
              "location only (LR)": p_loc, "trajectory features (LR)": p_lr, "location + trajectory (LR)": p_both}
    lines = ["| model | accuracy | AUC [95% cluster-bootstrap CI] | Brier | Brier skill | ECE |", "|---|---|---|---|---|---|"]
    out = {}
    for name, p in models.items():
        s = summarize(y, p)
        lo, hi = bootstrap_ci(roc_auc, y, p, groups=sid, n_boot=500)
        out[name] = s | {"auc_ci": (lo, hi)}
        lines.append(f"| {name} | {s['accuracy']:.3f} | {s['auc']:.3f} [{lo:.3f}, {hi:.3f}] | {s['brier']:.4f} | "
                     f"{s['brier_skill']:.3f} | {s['ece']:.3f} |")
    dl = delong_test(y, p_both, p_loc)
    full = LogisticRegression(lam=1e-6).fit(np.column_stack([dist, Xb]), y)
    red = LogisticRegression(lam=1e-6).fit(dist, y)
    G, pv = likelihood_ratio_test(red.loglik_, full.loglik_, Xb.shape[1])
    txt = "\n".join(lines) + (
        f"\n\nDeLong test, location+trajectory vs location only: dAUC = {dl['diff']:.3f} "
        f"(SE {dl['se']:.3f}), z = {dl['z']:.2f}, p = {dl['p']:.2g}.\n"
        f"Likelihood-ratio test for adding the {Xb.shape[1]} trajectory terms: G = {G:.1f}, p = {pv:.2g}.\n"
        f"n = {len(y)} shots, base rate {y.mean():.3f}, {len(np.unique(sid))} sessions (leave-one-session-out).")
    return txt, {"y": y, "models": models, "sid": sid, "X": X, "dist": dist}


def figures(recs, study, sessions, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True)
    # 1. entry-point error by variant
    fig, ax = plt.subplots(figsize=(7, 3.6))
    data = [[r["est"][v]["entry_pt_err_cm"] for r in recs if "entry_pt_err_cm" in r["est"].get(v, {})] for v in VARIANTS]
    ax.boxplot(data, showfliers=False)
    ax.set_xticks(range(1, len(VARIANTS) + 1), VARIANTS, rotation=20)
    ax.set_ylabel("entry-point error (cm)")
    ax.set_title("Predicted rim-plane entry point, 0.2 s before the rim")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); fig.savefig(f"{outdir}/entry_error_by_variant.png", dpi=150); plt.close(fig)
    # 2. calibration + reliability diagram
    y = study["y"]
    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    ax.plot([0, 1], [0, 1], ls="--", c="gray", lw=1)
    for name in ["physics P(make) (Monte-Carlo)", "location + trajectory (LR)", "location only (LR)"]:
        t = murphy_decomposition(y, study["models"][name], n_bins=8)["table"]
        ax.plot([r[2] for r in t], [r[3] for r in t], "o-", label=name)
    ax.set_xlabel("predicted P(make)"); ax.set_ylabel("observed frequency")
    ax.legend(fontsize=7); ax.set_title("Reliability diagram (LOSO)")
    fig.tight_layout(); fig.savefig(f"{outdir}/reliability.png", dpi=150); plt.close(fig)
    # 3. calibrated uncertainty: z-scores of entry error vs predicted sd
    z = [r["est"]["full"]["entry_pt_err_cm"] / r["est"]["full"]["entry_sd_cm"]
         for r in recs if "entry_sd_cm" in r["est"].get("full", {}) and "entry_pt_err_cm" in r["est"]["full"]]
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    ax.hist(z, bins=30, density=True, alpha=0.7, label="|error| / predicted sd")
    xs = np.linspace(0, 5, 200)
    ax.plot(xs, xs * np.exp(-xs ** 2 / 2), label="Rayleigh (ideal)")
    ax.set_xlabel("normalised entry error"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{outdir}/uncertainty_calibration.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=12)
    ap.add_argument("--shots", type=int, default=20)
    ap.add_argument("--calib-shots", type=int, default=6)
    ap.add_argument("--horizon", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="results/benchmark")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    jobs = [(s, a.seed * 1000 + s, a.shots, a.horizon, a.calib_shots) for s in range(a.sessions)]
    with Pool(a.workers) as pool:
        sessions = pool.map(run_session, jobs)
    recs = [r for s in sessions for r in s["records"]]
    with open(f"{a.out}/records.json", "w") as fh:
        json.dump(sessions, fh, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))
    calib_lines = ["| camera | |f err| (%) median | centre err (cm) median |", "|---|---|---|"]
    for k in ("no_refine", "full", "ba"):
        calib_lines.append(f"| {k} | {np.median([abs(s['calib'][k]['f_err_pct']) for s in sessions]):.2f} | "
                           f"{np.median([s['calib'][k]['center_err_cm'] for s in sessions]):.1f} |")
    learn_txt, study = learning_study(recs)
    figures(recs, study, sessions, f"{a.out}/figures")
    rel_ms = [r["est"]["release_err_ms"] for r in recs if "release_err_ms" in r["est"]]
    cut = [r["est"]["cutoff_before_rim_s"] for r in recs if "cutoff_before_rim_s" in r["est"]]
    report = f"""# Synthetic benchmark

{a.sessions} sessions x {a.shots} evaluated shots (+{a.calib_shots} calibration shots per session), seed {a.seed}.
Predictions use only frames ending {a.horizon:.2f} s (online rule) before the ball reaches the rim
(achieved: median {np.median(cut):.3f} s before the rim). Release-time error from pose: median {np.median(rel_ms):.1f} ms.
Runtime {time.time() - t0:.0f} s.

## Camera calibration (per session)

{chr(10).join(calib_lines)}

## 3-D trajectory and entry accuracy (ablations)

{accuracy_table(recs)}

`full`: gravity-fixed RANSAC + LM with drag ODE and size cue; `full_ba`: same with the session
bundle-adjusted camera; `no_drag`: parabola only; `no_gravity`: per-frame depth from apparent size and a free
quadratic; `no_size`: no apparent-diameter cue; `no_refine`: homography-only calibration.

## Make / miss prediction (from the `full` estimates)

{learn_txt}

Figures: `figures/entry_error_by_variant.png`, `figures/reliability.png`, `figures/uncertainty_calibration.png`.
"""
    with open(f"{a.out}/report.md", "w") as fh:
        fh.write(report)
    print(report)


if __name__ == "__main__":
    main()
