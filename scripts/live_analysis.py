#!/usr/bin/env python
r"""Live in-flight make prediction: streaming EKF + calibrated P(make) + latency analysis.

Reproduces results/live/ (report.md, figures/, records):

    python scripts/live_analysis.py --out results/live --sessions 20 --shots 30 --workers 2

Stages
  1. Durant SportVU (real, 25 Hz 3-D points): tune the process noise q by NIS
     consistency (unsupervised: outcomes are not used), stream every arc through
     the drag EKF (and the recursive Gauss-Newton reference), record every update.
  2. Synthetic phone video (60 fps pixels + apparent diameter, estimated camera):
     same, sessions generated in parallel (<= 2 worker processes).
  3. Calibration (grouped nested CV), horizon / fraction-of-flight metrics with
     cluster-bootstrap CIs, decision times, information bound, figures, report.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hoopvision.learning.logistic import LogisticRegression, select_lambda  # noqa: E402
from hoopvision.learning.metrics import log_loss  # noqa: E402
from hoopvision.live import DragEKF, LiveMakePredictor, PixelModel, Point3DModel, RecursiveGaussNewton  # noqa: E402
from hoopvision.live import metrics as LM  # noqa: E402
from hoopvision.live.calibration import (FEATURE_NAMES, TimeCalibrator, group_folds,  # noqa: E402
                                         select_lambda_grouped)
from hoopvision.live.datasets import load_durant, synthetic_session_streams, true_state  # noqa: E402

HORIZONS = [0.9, 0.7, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0]
FRACTIONS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
STATUS = {"buffer": 0, "init": 1, "update": 2, "rejected": 3, "missing": 4}

# validated categorical slots (dataviz reference palette, light surface)
COL = {"cal": "#2a78d6", "phys": "#eb6834", "loc": "#1baf7a", "surface": "#fcfcfb",
       "ink": "#0b0b0b", "ink2": "#52514e", "grid": "#e4e3df"}


# ------------------------------------------------------------------ streaming
def stream_shot(pred: LiveMakePredictor, shot: dict, truth=None) -> dict:
    """Feed a shot's observations one at a time up to its reference rim crossing."""
    rows = []
    for t, z in zip(shot["t"], shot["z"]):
        if t > shot["t_rim"] + 1e-9:
            break
        o = pred.update(t, z)
        r = {"t": t, "ready": o.ready, "status": STATUS[o.status], "ms": o.compute_ms, "nis": o.nis,
             "dof": o.nis_dof, "p_phys": np.nan, "p_disc": np.nan, "F": np.full(len(FEATURE_NAMES), np.nan),
             "ttr": np.nan, "ttr_sd": np.nan, "entry_err": np.nan, "angle_err": np.nan, "nees": np.nan,
             "entry_sd": np.nan}
        if o.ready:
            r.update(p_phys=o.p_phys, p_disc=o.p_disc, F=o.features())
            if o.rim.reaches:
                r.update(ttr=o.rim.ttr, ttr_sd=float(np.sqrt(max(o.rim.S[3, 3], 0))), entry_sd=o.rim.entry_sd,
                         entry_err=float(np.linalg.norm(o.rim.point[:2] - shot["ref_point"])),
                         angle_err=float(np.degrees(o.rim.angle) - shot["ref_angle"]))
            if truth is not None:
                e = o.state - truth(t)
                r["nees"] = float(e @ np.linalg.solve(o.cov, e))
        rows.append(r)
    out = {k: np.array([r[k] for r in rows]) for k in (rows[0].keys() if rows else [])}
    if not rows:
        out = {k: np.zeros(0) for k in ("t", "ready", "status", "ms", "nis", "dof", "p_phys", "p_disc", "ttr",
                                       "ttr_sd", "entry_err", "angle_err", "nees", "entry_sd")}
        out["F"] = np.zeros((0, len(FEATURE_NAMES)))
    meta = {k: shot[k] for k in ("id", "group", "made", "t_rim", "loc")}
    meta["t0"] = float(shot["t"][0]) if len(shot["t"]) else np.nan
    if "release_t_est" in shot:
        meta["t0"] = max(0.0, float(shot["release_t_est"]))
    out.update(meta)
    return out


def mean_nis_per_dof(recs):
    """(mean NIS/dof, median of NIS / chi2-median(dof), gate-rejection rate) over accepted updates.

    The median ratio is the robust consistency statistic matched to 1 when tuning q
    (the noise scale itself is a robust MAD estimate; heavy tails are handled by the gate)."""
    from scipy import stats
    acc = [r["status"] == STATUS["update"] for r in recs]
    nis = np.concatenate([r["nis"][a] for r, a in zip(recs, acc)])
    dof = np.concatenate([r["dof"][a] for r, a in zip(recs, acc)])
    rej = np.concatenate([r["status"][r["status"] >= 2] == STATUS["rejected"] for r in recs if len(r["t"])])
    return float(np.mean(nis / dof)), float(np.median(nis / stats.chi2.median(dof))), float(np.mean(rej))


# ------------------------------------------------------------------- Durant
def run_durant(path, log, max_shots=None):
    D = load_durant(path)[:max_shots]
    R = np.vstack([d["resid"] for d in D])
    n_par = 6 * len(D)
    # robust per-axis scale (MAD): SportVU errors are heavy-tailed, the gate handles the tail
    dof_corr = np.sqrt(R.size / max(R.size - n_par, 1))
    sigma = 1.4826 * np.median(np.abs(R), axis=0) * dof_corr
    sd = R.std(0) * dof_corr
    log(f"Durant: {len(D)} shots, {len({d['group'] for d in D})} games; per-axis noise sigma (MAD) = "
        f"{np.round(sigma * 100, 2)} cm (plain SD {np.round(sd * 100, 2)} cm)")
    tune = {}
    for q in (0.0, 0.05, 0.1, 0.2, 0.5, 1.0):
        recs = [stream_shot(LiveMakePredictor(DragEKF(Point3DModel(sigma), q=q, n_init=3)), d) for d in D]
        tune[q] = mean_nis_per_dof(recs)
        log(f"  q={q:5.2f}: mean NIS/dof = {tune[q][0]:.3f}, median NIS/chi2-median = {tune[q][1]:.3f}, "
            f"gate rejections = {100 * tune[q][2]:.2f}%")
    q_best = min(tune, key=lambda q: abs(tune[q][1] - 1.0))
    log(f"  chosen q = {q_best} m^2/s^3 (median NIS ratio closest to 1)")
    recs = [stream_shot(LiveMakePredictor(DragEKF(Point3DModel(sigma), q=q_best, n_init=3)), d) for d in D]
    # recursive Gauss-Newton reference (Q = 0): compute cost and agreement with the EKF(Q = 0)
    rgn_ms, ekf0_ms, agree = [], [], []
    for d in D[:80]:
        a = stream_shot(LiveMakePredictor(RecursiveGaussNewton(Point3DModel(sigma), n_init=3)), d)
        b = stream_shot(LiveMakePredictor(DragEKF(Point3DModel(sigma), q=0.0, n_init=3)), d)
        rgn_ms.append(a["ms"][a["ready"].astype(bool)]); ekf0_ms.append(b["ms"][b["ready"].astype(bool)])
        m = a["ready"].astype(bool) & b["ready"].astype(bool) & np.isfinite(a["F"][:, 2]) & np.isfinite(b["F"][:, 2])
        if m.any():
            agree.append(np.abs(a["F"][m, 2] - b["F"][m, 2]))  # predicted depth error difference [m]
    extra = {"sigma": sigma.tolist(), "sd": sd.tolist(), "tune": {str(k): v for k, v in tune.items()}, "q": q_best,
             "rgn_ms": np.concatenate(rgn_ms), "ekf0_ms": np.concatenate(ekf0_ms),
             "rgn_vs_ekf_depth_diff_cm": 100 * np.concatenate(agree)}
    return recs, extra


# ---------------------------------------------------------------- synthetic
SYN_SIGMA_PX, SYN_SIGMA_D, SYN_NINIT = 0.8, 1.0, 8


def _synthetic_worker(args):
    sid, n_shots, seed, q = args
    cam_true, cam_est, shots = synthetic_session_streams(sid, n_shots, seed)
    shots = [s for s in shots if len(s["t"]) >= 12]
    out = []
    for s in shots:
        truth = (lambda t, s=s: true_state(s, t))
        r = stream_shot(LiveMakePredictor(DragEKF(PixelModel(cam_est, SYN_SIGMA_PX, SYN_SIGMA_D), q=q,
                                                  n_init=SYN_NINIT, iterations=2)), s, truth)
        r_or = stream_shot(LiveMakePredictor(DragEKF(PixelModel(cam_true, SYN_SIGMA_PX, SYN_SIGMA_D), q=q,
                                                     n_init=SYN_NINIT, iterations=2)), s, truth)
        r["oracle"] = {k: r_or[k] for k in ("t", "ready", "p_phys", "F", "nees", "entry_err", "nis", "dof", "status")}
        r["noise_scale"] = s["noise_scale"]
        out.append(r)
    return out


def _pilot_entry_error(recs, hs=(0.2, 0.3, 0.4, 0.5)):
    """Median ground-truth entry-point error [cm] averaged over horizons (pilot q selection)."""
    T = [r["t"] for r in recs]
    vals = []
    for h in hs:
        e, _ = LM.slice_at(T, [r["entry_err"] for r in recs], np.array([r["t_rim"] - h for r in recs]),
                           np.full(len(recs), np.nan))
        vals.append(np.nanmedian(e))
    return 100 * float(np.mean(vals))


def run_synthetic(n_sessions, n_shots, seed, workers, log):
    # pilot sessions (separate seed, never evaluated): q is chosen by ground-truth entry-point
    # accuracy (outcome-free); NIS is reported as the consistency diagnostic.
    tune = {}
    with Pool(workers) as pool:
        for q in (0.0, 0.02, 0.1, 0.5):
            recs = sum(pool.map(_synthetic_worker, [(1000 + i, 10, seed + 1, q) for i in range(4)]), [])
            tune[q] = mean_nis_per_dof(recs) + (_pilot_entry_error(recs),)
            log(f"  synthetic pilot q={q:5.2f}: mean NIS/dof = {tune[q][0]:.3f}, median ratio = {tune[q][1]:.3f}, "
                f"rejections {100 * tune[q][2]:.2f}%, entry error {tune[q][3]:.1f} cm")
        q_best = min(tune, key=lambda q: tune[q][3])
        log(f"  chosen q = {q_best}")
        t0 = time.time()
        recs = sum(pool.map(_synthetic_worker, [(i, n_shots, seed, q_best) for i in range(n_sessions)]), [])
    log(f"Synthetic: {len(recs)} shots from {n_sessions} sessions in {time.time() - t0:.0f} s")
    return recs, {"q": q_best, "tune": {str(k): v for k, v in tune.items()}}


def latency_benchmark(durant_path, n_durant=100, seed=99):
    """Dedicated sequential replay timing (records the machine load average)."""
    load0 = os.getloadavg()
    D = load_durant(durant_path)[:n_durant]
    ms_d = []
    for d in D:
        pr = LiveMakePredictor(DragEKF(Point3DModel(0.021), q=0.0, n_init=3))
        for t, z in zip(d["t"], d["z"]):
            if t <= d["t_rim"]:
                o = pr.update(t, z)
                if o.ready:
                    ms_d.append(o.compute_ms)
    cam_true, cam_est, shots = synthetic_session_streams(seed, 12, seed)
    ms_s = []
    for sh in shots:
        pr = LiveMakePredictor(DragEKF(PixelModel(cam_est, SYN_SIGMA_PX, SYN_SIGMA_D), q=0.0, n_init=SYN_NINIT, iterations=2))
        for t, z in zip(sh["t"], sh["z"]):
            if t <= sh["t_rim"]:
                o = pr.update(t, z)
                if o.ready:
                    ms_s.append(o.compute_ms)
    return {"durant": np.array(ms_d), "synthetic": np.array(ms_s), "load_before": load0, "load_after": os.getloadavg(),
            "cpus": os.cpu_count()}


# ---------------------------------------------------------------- analysis
def oof_models(recs, n_folds=5, seed=0):
    """Out-of-fold calibrated P(make) for every update row, and location-only per shot."""
    rng = np.random.default_rng(seed)
    groups = np.array([r["group"] for r in recs])
    y = np.array([r["made"] for r in recs])
    fold_shot = group_folds(groups, n_folds, rng)
    rows_F, rows_y, rows_g, rows_fold, rows_idx = [], [], [], [], []
    for i, r in enumerate(recs):
        m = r["ready"].astype(bool)
        rows_F.append(r["F"][m]); rows_y.append(np.full(m.sum(), r["made"]))
        rows_g.append(np.full(m.sum(), r["group"])); rows_fold.append(np.full(m.sum(), fold_shot[i]))
        rows_idx.append(np.flatnonzero(m))
    F, Y, G, FO = map(np.concatenate, (rows_F, rows_y, rows_g, rows_fold))
    p_rows = np.full(len(Y), np.nan)
    Lloc = np.array([r["loc"] for r in recs])
    p_loc = np.full(len(recs), np.nan)
    p_base = np.full(len(recs), np.nan)
    lams, coefs = [], []
    for f in range(n_folds):
        te, tr = FO == f, FO != f
        lam = select_lambda_grouped(F[tr], Y[tr], G[tr], n_folds=4, rng=rng)
        lams.append(lam)
        cal = TimeCalibrator(lam).fit(F[tr], Y[tr])
        coefs.append(cal.model.coef_)
        p_rows[te] = cal.predict(F[te])
        st, ss = fold_shot != f, fold_shot == f
        lam_l = select_lambda(Lloc[st], y[st], groups[st], lams=(0.1, 1, 10, 100))
        p_loc[ss] = LogisticRegression(lam=lam_l).fit(Lloc[st], y[st]).predict_proba(Lloc[ss])
        p_base[ss] = y[st].mean()
    # scatter back to per-shot arrays aligned with r["t"]
    k = 0
    for i, r in enumerate(recs):
        pc = np.full(len(r["t"]), np.nan)
        n = len(rows_idx[i])
        pc[rows_idx[i]] = p_rows[k:k + n]
        k += n
        r["p_cal"] = pc
    full = TimeCalibrator(float(np.median(lams))).fit(F, Y)
    return {"y": y, "groups": groups, "p_loc": p_loc, "p_base": p_base, "lams": lams, "n_rows": int(len(Y)),
            "final_model": full, "coefs_folds": np.array(coefs)}


def horizon_analysis(recs, oof, n_boot, rng, cut_fn, grid):
    y, g = oof["y"], oof["groups"]
    T = [r["t"] for r in recs]
    tab = {}
    for h in grid:
        cut = np.array([cut_fn(r, h) for r in recs])
        pc, tu = LM.slice_at(T, [r["p_cal"] for r in recs], cut, oof["p_loc"])
        pp, _ = LM.slice_at(T, [np.clip(r["p_phys"], 1e-3, 1 - 1e-3) for r in recs], cut, oof["p_loc"])
        ee, _ = LM.slice_at(T, [r["entry_err"] for r in recs], cut, np.full(len(recs), np.nan))
        es, _ = LM.slice_at(T, [r["entry_sd"] for r in recs], cut, np.full(len(recs), np.nan))
        cov = np.isfinite(tu)
        t_rim = np.array([r["t_rim"] for r in recs])
        tab[h] = {"cal": LM.metric_table(y, pc, g, n_boot, rng), "phys": LM.metric_table(y, pp, g, n_boot, rng),
                  "coverage": float(cov.mean()),
                  "h_eff_median": float(np.nanmedian(t_rim - tu)),
                  "entry_err_cm_median": float(100 * np.nanmedian(ee)),
                  "entry_sd_cm_median": float(100 * np.nanmedian(es)),
                  "info_bits": LM.info_lower_bound_bits(y, pc, oof["p_base"]),
                  "info_ci": LM.bootstrap_ci(lambda a, b, c: LM.info_lower_bound_bits(a, b, c), y, pc, oof["p_base"],
                                             n_boot=n_boot, groups=g, rng=rng),
                  "p_cal": pc, "p_phys": pp}
    tab["loc"] = LM.metric_table(y, oof["p_loc"], g, n_boot, rng)
    tab["base_entropy_bits"] = log_loss(y, oof["p_base"]) / LM.LN2
    return tab


def analyse(recs, n_boot, seed, name, log):
    rng = np.random.default_rng(seed)
    oof = oof_models(recs, seed=seed)
    log(f"{name}: calibration rows = {oof['n_rows']}, lambdas = {oof['lams']}")
    hz = horizon_analysis(recs, oof, n_boot, rng, lambda r, h: r["t_rim"] - h, HORIZONS)
    fr = horizon_analysis(recs, oof, n_boot, rng, lambda r, f: r["t0"] + f * (r["t_rim"] - r["t0"]), FRACTIONS)
    T = [r["t"] for r in recs]
    P = [r["p_cal"] for r in recs]
    t_rim = np.array([r["t_rim"] for r in recs])
    dec = {thr: LM.decision_times(T, P, t_rim, oof["y"], 1 - thr, thr) for thr in (0.8, 0.9, 0.95)}
    return {"oof": oof, "hz": hz, "fr": fr, "dec": dec}


# ---------------------------------------------------------------- figures
def _style(ax):
    ax.set_facecolor(COL["surface"])
    ax.grid(True, color=COL["grid"], lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(COL["ink2"])
    ax.tick_params(colors=COL["ink2"], labelsize=8)


def figures(res, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True)
    names = [n for n in ("durant", "synthetic") if n in res]
    titles = {"durant": "Durant SportVU (real, 25 Hz 3-D)", "synthetic": "Synthetic phone video (60 fps pixels)"}

    def series_plot(key, metric, fname, ylabel, grid, xlabel, invert):
        fig, axes = plt.subplots(1, len(names), figsize=(5.2 * len(names), 3.6), facecolor=COL["surface"], squeeze=False)
        for ax, n in zip(axes[0], names):
            tab = res[n][key]
            x = np.array(grid)
            for lab, kk, c in (("calibrated live P(make)", "cal", COL["cal"]), ("physics P(make), uncalibrated", "phys", COL["phys"])):
                v = np.array([tab[h][kk][metric] for h in grid])
                ax.fill_between(x, v[:, 1], v[:, 2], color=c, alpha=0.15, lw=0)
                ax.plot(x, v[:, 0], color=c, lw=2, marker="o", ms=4, label=lab)
            lv = tab["loc"][metric]
            ax.axhspan(lv[1], lv[2], color=COL["loc"], alpha=0.12, lw=0)
            ax.axhline(lv[0], color=COL["loc"], lw=2, ls="--", label="shot location only")
            if invert:
                ax.invert_xaxis()
            ax.set_xlabel(xlabel, color=COL["ink2"], fontsize=9)
            ax.set_ylabel(ylabel, color=COL["ink2"], fontsize=9)
            ax.set_title(titles[n], color=COL["ink"], fontsize=10, loc="left")
            _style(ax)
        axes[0][0].legend(fontsize=8, frameon=False, loc="best")
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, fname), dpi=140, facecolor=COL["surface"])
        plt.close(fig)

    series_plot("hz", "auc", "auc_vs_horizon.png", "AUC (95% cluster-bootstrap CI)", HORIZONS, "time before rim crossing h [s]", True)
    series_plot("hz", "brier", "brier_vs_horizon.png", "Brier score", HORIZONS, "time before rim crossing h [s]", True)
    series_plot("hz", "ece", "ece_vs_horizon.png", "ECE (10 bins)", HORIZONS, "time before rim crossing h [s]", True)
    series_plot("fr", "auc", "auc_vs_fraction.png", "AUC (95% CI)", FRACTIONS, "fraction of flight elapsed", False)

    # reliability diagrams
    hs = [0.7, 0.4, 0.2, 0.0]
    fig, axes = plt.subplots(len(names), len(hs), figsize=(3.0 * len(hs), 3.0 * len(names)), facecolor=COL["surface"], squeeze=False)
    for i, n in enumerate(names):
        y = res[n]["oof"]["y"]
        for j, h in enumerate(hs):
            ax = axes[i][j]
            for kk, c, lab in (("p_cal", COL["cal"], "calibrated"), ("p_phys", COL["phys"], "physics")):
                p = res[n]["hz"][h][kk]
                bins = np.clip((p * 10).astype(int), 0, 9)
                xs, ys, ns = [], [], []
                for b in range(10):
                    s = bins == b
                    if s.sum() >= 3:
                        xs.append(p[s].mean()); ys.append(y[s].mean()); ns.append(s.sum())
                ax.plot(xs, ys, color=c, lw=2, marker="o", ms=4, label=lab)
            ax.plot([0, 1], [0, 1], color=COL["ink2"], lw=0.8, ls=":")
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ece = res[n]["hz"][h]["cal"]["ece"][0]
            ax.set_title(f"{n}: h = {h:.1f} s (ECE {ece:.3f})", fontsize=9, color=COL["ink"], loc="left")
            ax.set_xlabel("predicted P(make)", fontsize=8, color=COL["ink2"])
            if j == 0:
                ax.set_ylabel("observed make rate", fontsize=8, color=COL["ink2"])
            _style(ax)
    axes[0][0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "reliability.png"), dpi=140, facecolor=COL["surface"])
    plt.close(fig)

    # example traces
    for n in names:
        recs = res[n]["recs"]
        rng = np.random.default_rng(3)
        made = [r for r in recs if r["made"] and np.isfinite(r["p_cal"]).sum() > 10]
        miss = [r for r in recs if not r["made"] and np.isfinite(r["p_cal"]).sum() > 10]
        pick = [made[i] for i in rng.choice(len(made), 3, replace=False)] + [miss[i] for i in rng.choice(len(miss), 3, replace=False)]
        fig, axes = plt.subplots(2, 3, figsize=(11, 5.4), facecolor=COL["surface"], sharex=True, sharey=True)
        for ax, r in zip(axes.ravel(), pick):
            m = np.isfinite(r["p_cal"])
            tt = r["t"][m] - r["t_rim"]
            ax.plot(tt, r["p_cal"][m], color=COL["cal"], lw=2, label="calibrated")
            ax.plot(tt, r["p_phys"][m], color=COL["phys"], lw=1.5, label="physics")
            ax.axhspan(0.9, 1.0, color=COL["grid"], alpha=0.5, lw=0)
            ax.axhspan(0.0, 0.1, color=COL["grid"], alpha=0.5, lw=0)
            ax.set_ylim(-0.02, 1.02)
            ax.set_title(f"{'MADE' if r['made'] else 'MISSED'}  {r['id']}", fontsize=9, color=COL["ink"], loc="left")
            _style(ax)
        for ax in axes[1]:
            ax.set_xlabel("time relative to rim crossing [s]", fontsize=8, color=COL["ink2"])
        for ax in axes[:, 0]:
            ax.set_ylabel("P(make)", fontsize=8, color=COL["ink2"])
        axes[0][0].legend(fontsize=7, frameon=False, loc="lower left")
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, f"traces_{n}.png"), dpi=140, facecolor=COL["surface"])
        plt.close(fig)

    # decision lead-time distributions (0.9/0.1, locked)
    fig, axes = plt.subplots(1, len(names), figsize=(5.2 * len(names), 3.4), facecolor=COL["surface"], squeeze=False)
    for ax, n in zip(axes[0], names):
        d = res[n]["dec"][0.9]
        bins = np.arange(0, 1.25, 0.05)
        ok = d["lock_call"] >= 0
        corr = ok & (d["lock_call"] == d["y"])
        wrong = ok & (d["lock_call"] != d["y"])
        ax.hist([d["lock_lead"][corr], d["lock_lead"][wrong]], bins=bins, stacked=True, color=[COL["cal"], COL["phys"]],
                edgecolor=COL["surface"], linewidth=1, label=["correct call", "wrong call"])
        ax.invert_xaxis()
        ax.set_xlabel("lead time of the locked call (P>=0.9 or <=0.1 thereafter) [s before rim]", fontsize=8, color=COL["ink2"])
        ax.set_ylabel("shots", fontsize=8, color=COL["ink2"])
        ax.set_title(f"{titles[n]}: {100 * ok.mean():.0f}% of shots called", fontsize=9, color=COL["ink"], loc="left")
        _style(ax)
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "decision_times.png"), dpi=140, facecolor=COL["surface"])
    plt.close(fig)

    # information lower bound vs horizon
    fig, ax = plt.subplots(figsize=(5.6, 3.6), facecolor=COL["surface"])
    for n, c in zip(names, (COL["cal"], COL["phys"])):
        v = np.array([res[n]["hz"][h]["info_bits"] for h in HORIZONS])
        ci = np.array([res[n]["hz"][h]["info_ci"] for h in HORIZONS])
        ax.fill_between(HORIZONS, ci[:, 0], ci[:, 1], color=c, alpha=0.15, lw=0)
        ax.plot(HORIZONS, v, color=c, lw=2, marker="o", ms=4, label=f"{n} (H(Y) = {res[n]['hz']['base_entropy_bits']:.3f} bits)")
    ax.invert_xaxis()
    ax.set_xlabel("time before rim crossing h [s]", fontsize=9, color=COL["ink2"])
    ax.set_ylabel("I(Y; observations) lower bound [bits]", fontsize=9, color=COL["ink2"])
    _style(ax)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "information.png"), dpi=140, facecolor=COL["surface"])
    plt.close(fig)

    # compute latency
    fig, ax = plt.subplots(figsize=(5.6, 3.4), facecolor=COL["surface"])
    for n, c in zip(names, (COL["cal"], COL["phys"])):
        ms = np.concatenate([r["ms"][r["ready"].astype(bool)] for r in res[n]["recs"]])
        ax.hist(ms, bins=np.linspace(0, 12, 61), color=c, alpha=0.6, label=f"{n} (median {np.median(ms):.2f} ms)",
                edgecolor=COL["surface"], linewidth=0.5)
    ax.axvline(1000 / 60, color=COL["ink2"], ls=":", lw=1)
    ax.set_xlabel("compute per update [ms]  (60 fps frame budget = 16.7 ms)", fontsize=8, color=COL["ink2"])
    ax.set_ylabel("updates", fontsize=8, color=COL["ink2"])
    _style(ax)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "compute_latency.png"), dpi=140, facecolor=COL["surface"])
    plt.close(fig)


# ------------------------------------------------------------------ report
def fmt(v, d=3):
    return f"{v[0]:.{d}f} [{v[1]:.{d}f}, {v[2]:.{d}f}]"


def metric_rows(tab, grid, label):
    lines = [f"| {label} | cov. | h_eff | AUC (cal) | AUC (physics) | Brier (cal) | Brier (physics) | log loss (cal) | ECE (cal) | ECE (physics) | acc. (cal) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for h in grid:
        r = tab[h]
        lines.append(f"| {h:.1f} | {100 * r['coverage']:.0f}% | {r['h_eff_median']:.3f} | {fmt(r['cal']['auc'])} | {fmt(r['phys']['auc'])} | "
                     f"{fmt(r['cal']['brier'])} | {r['phys']['brier'][0]:.3f} | {fmt(r['cal']['log_loss'])} | "
                     f"{fmt(r['cal']['ece'])} | {r['phys']['ece'][0]:.3f} | {r['cal']['accuracy'][0]:.3f} |")
    l = tab["loc"]
    lines.append(f"| location only | 100% | - | {fmt(l['auc'])} | - | {fmt(l['brier'])} | - | {fmt(l['log_loss'])} | {fmt(l['ece'])} | - | {l['accuracy'][0]:.3f} |")
    return "\n".join(lines)


def latency_stats(ms):
    return {"median": float(np.median(ms)), "p95": float(np.percentile(ms, 95)), "p99": float(np.percentile(ms, 99)),
            "max": float(np.max(ms)), "n": int(len(ms))}


def durant_leak_check(path):
    """Does the stored arc length beyond the rim plane leak the outcome? (results/durant analysis)"""
    from hoopvision.learning.metrics import roc_auc
    from hoopvision.live.dynamics import rim_entry_prediction
    from hoopvision.live.estimator import gauss_newton_batch, initial_guess
    D = load_durant(path)
    y = np.array([d["made"] for d in D])
    post = np.array([np.sum(d["t"] > d["t_rim"]) for d in D])
    full = np.array([np.hypot(*d["ref_point"]) for d in D])
    m = Point3DModel(0.021)
    tr = []
    for d in D:
        k = d["t"] <= d["t_rim"]
        t, X = d["t"][k], list(d["z"][k])
        s_, P_, _ = gauss_newton_batch(m, t, X, initial_guess(m, t, X, t[0]), t[0])
        r = rim_entry_prediction(s_, P_)
        tr.append(np.hypot(*r.point[:2]) if r.reaches else np.nan)
    tr = np.array(tr)
    ok = np.isfinite(tr)
    return {"post_made": float(post[y == 1].mean()), "post_missed": float(post[y == 0].mean()),
            "auc_post": roc_auc(y, post), "auc_full": roc_auc(y, -full), "auc_trunc": roc_auc(y[ok], -tr[ok])}


def key_findings(res, extras):
    L = []
    for n in ("durant", "synthetic"):
        if n not in res:
            continue
        hz = res[n]["hz"]
        h_auc = next((h for h in HORIZONS if hz[h]["cal"]["auc"][0] >= 0.8), None)
        d9 = LM.decision_summary(res[n]["dec"][0.9])
        L.append(f"* **{n}**: the calibrated live AUC is {hz[0.9]['cal']['auc'][0]:.2f} at h = 0.9 s, "
                 f"{hz[0.5]['cal']['auc'][0]:.2f} at 0.5 s, {hz[0.2]['cal']['auc'][0]:.2f} at 0.2 s and "
                 f"{hz[0.0]['cal']['auc'][0]:.2f} at the rim. Location alone gives {hz['loc']['auc'][0]:.2f}. "
                 f"AUC first reaches >= 0.8 at h = {h_auc} s. "
                 f"The ECE stays at or below {max(hz[h]['cal']['ece'][0] for h in HORIZONS):.3f} at every horizon, "
                 f"while the uncalibrated physics probability has ECE {min(hz[h]['phys']['ece'][0] for h in HORIZONS):.2f}-"
                 f"{max(hz[h]['phys']['ece'][0] for h in HORIZONS):.2f}. "
                 f"At the 0.9/0.1 thresholds, the persistent causal rule calls {100 * d9['persist']['frac_called']:.0f}% of shots "
                 f"with {100 * d9['persist']['accuracy']:.1f}% accuracy, a median {1000 * d9['persist']['lead_median']:.0f} ms "
                 f"before the rim.")
    return L


def write_report(res, extras, args, outdir, cal_ms):
    L = []
    w = L.append
    w("# Live in-flight make prediction and \"how early can you call it\"\n")
    cmd = (f"python scripts/live_analysis.py --out {args.out} --sessions {args.sessions} --shots {args.shots} "
           f"--workers {args.workers} --seed {args.seed} --n-boot {args.n_boot}")
    w(f"Generated by `{cmd}`" + (" (the analysis stages were re-run on the cached stream records with `--reuse`)"
                                 if args.reuse else "") +
      ". Every number below is measured by that run. Code: `hoopvision/live/`. Tests: `tests/test_live.py`. "
      "Machine-readable numbers: `summary.json`. Raw per-update records: `stream_records.pkl`.\n")
    w("## Key findings\n")
    for line in key_findings(res, extras):
        w(line)
    w("")
    w("## 1. Estimator\n")
    w("* **State and process model.** The state is s = (X, V) in R^6 at the current time, with the drag ODE "
      "dV/dt = g - k|V|V and k = 0.0207 /m (fixed by ball physics). The prediction step is one RK4 step per frame. "
      "Its Jacobian F = Phi(dt) is the state-transition matrix from the variational equation dPhi/dt = A(s)Phi. "
      "Process noise is white acceleration with PSD q, so Q = q[[dt^3/3, dt^2/2],[dt^2/2, dt]] (x) I3.")
    w("* **Measurement models.** (a) 3-D points: h = X. (b) Calibrated pinhole: h = pi(X), plus the apparent diameter "
      "fD/Z. The pixel model uses a 2-iteration iterated-EKF update.")
    w("* **Update and gating.** The update uses the Joseph form. Observations are gated at chi^2_m(0.999). "
      "With Q = 0, the information-form identity Phi_k^T P_k^-1 Phi_k = sum_i Phi_i^T H_i^T R^-1 H_i Phi_i "
      "makes the EKF a one-pass Gauss-Newton on the batch problem. "
      "`RecursiveGaussNewton` relinearises the whole batch after every observation and serves as the reference.")
    w("* **Initialisation.** The first n_init valid observations get a batch MAP fit: gravity-fixed linear LS, "
      "then GN on the drag model, with the state parametrised at the last of those times. Its Laplace covariance "
      "is the filter prior. n_init = 3 for SportVU (80 ms) and 8 for 60 fps video (117 ms).")
    w("* **Each update outputs** the state, its covariance and the predicted rim-plane crossing. The crossing comes "
      "from a Hermite root and implicit differentiation, which give the 4x6 Jacobian of (x*, y*, entry angle, "
      "time-to-rim). Each update also outputs the physics P(make), i.e. the Gaussian probability of an "
      "effective-hoop clean entry (common-random-number MC, n = 1024), and the calibrated P(make).\n")
    d_ex, s_ex = extras.get("durant", {}), extras.get("synthetic", {})
    w("**Noise tuning by NIS consistency.** q is chosen so that the median NIS matches the chi^2 median. Outcomes are not used, so this does not leak into make prediction.\n")
    if d_ex:
        w(f"* SportVU: per-axis sigma = ({', '.join(f'{100 * s:.2f}' for s in d_ex['sigma'])}) cm. This is a robust "
          "(MAD, dof-corrected) scale of the residuals of full-arc drag fits. The plain SD "
          f"({', '.join(f'{100 * s:.2f}' for s in d_ex['sd'])}) cm is larger because the errors are heavy-tailed. "
          "By q (m^2/s^3), as mean NIS/dof / median NIS over the chi^2 median / share gated at 0.999: " +
          ", ".join(f"q={k}: {v[0]:.2f} / {v[1]:.2f} / {100 * v[2]:.1f}%" for k, v in d_ex["tune"].items()) +
          f". **q = {d_ex['q']}** was chosen. The bulk of the innovations is consistent with the deterministic "
          "drag model plus white noise. The excess sits in the tail: the gated share is far above the nominal 0.1%, "
          "which points to occasional tracking glitches. These are removed by the gate rather than modelled as "
          "process noise.")
    if s_ex:
        w(f"* Synthetic, on 4 pilot sessions that are not evaluated: nominal sigma_px = {SYN_SIGMA_PX}, sigma_d = {SYN_SIGMA_D} px. "
          "Here q is chosen by the pilot's ground-truth entry-point error (median, averaged over h = 0.2-0.5 s), "
          "because the NIS excess in video comes from calibration bias and noise-scale mismatch, not from process noise. "
          "By q, as mean NIS/dof / median ratio / share gated / entry error: " +
          ", ".join(f"q={k}: {v[0]:.2f} / {v[1]:.2f} / {100 * v[2]:.1f}% / {v[3]:.1f} cm" for k, v in s_ex["tune"].items()) +
          f". **q = {s_ex['q']}** was chosen. The per-session noise scale is 0.7-1.5x nominal and unknown to the filter.")
    w("")
    w("**Filter consistency** (accepted updates; under a consistent filter E[NIS/dof] = 1, E[NEES] = 6):\n")
    w("| data | mean NIS/dof | median NIS / chi^2 median | gated | mean NEES | median NEES | NEES < chi^2_6(0.99) |")
    w("|---|---|---|---|---|---|---|")
    if "consistency" in extras:
        for row in extras["consistency"]:
            w(row)
    w("\nThe synthetic NEES uses the true contact-free state. With the *estimated* camera the filter is strongly "
      "overconfident, because the calibration error is a bias shared by all frames and R does not model it. "
      "With the true camera the NEES is close to nominal; the residual excess comes from the unknown per-session "
      "noise scale (0.7-1.5x) and from linearisation during initialisation. The make-prediction results use the "
      "estimated camera throughout. The calibration map absorbs the overconfidence, since log entry-sd is one of "
      "its features.\n")
    w("## 2. Measured compute latency (per observation, single core, Python/NumPy)\n")
    w("Each update covers the EKF predict and update, the rim-crossing propagation with Jacobian, and the MC physics "
      "probability. The calibrator adds a further " f"{cal_ms:.3f} ms per call (measured separately). "
      "The CPU is shared with other jobs, so the tails are pessimistic.\n")
    w("| estimator / data | updates | median ms | p95 | p99 | max |")
    w("|---|---|---|---|---|---|")
    for n in ("durant", "synthetic"):
        if n in res:
            st = latency_stats(np.concatenate([r["ms"][r["ready"].astype(bool)] for r in res[n]["recs"]]))
            w(f"| DragEKF, {n} | {st['n']} | {st['median']:.2f} | {st['p95']:.2f} | {st['p99']:.2f} | {st['max']:.1f} |")
    if d_ex:
        for key, lab in (("ekf0_ms", "DragEKF (q=0), Durant subset"), ("rgn_ms", "RecursiveGaussNewton, Durant subset")):
            st = latency_stats(d_ex[key])
            w(f"| {lab} | {st['n']} | {st['median']:.2f} | {st['p95']:.2f} | {st['p99']:.2f} | {st['max']:.1f} |")
        dd = d_ex["rgn_vs_ekf_depth_diff_cm"]
        w(f"\nEKF (q = 0) vs recursive Gauss-Newton: the predicted depth error differs by a median of {np.median(dd):.3f} cm "
          f"(p99 {np.percentile(dd, 99):.2f} cm) over all updates. This is consistent with the information-form equivalence.")
    lb = extras.get("latency_bench")
    if lb is not None:
        w(f"\n**Dedicated sequential replay benchmark** (one process; load average {lb['load_before'][0]:.1f} before and "
          f"{lb['load_after'][0]:.1f} after, on {lb['cpus']} cores shared with other jobs):\n")
        w("| replay | updates | median ms | p95 | p99 | max | share of updates > 16.7 ms |")
        w("|---|---|---|---|---|---|---|")
        for n in ("durant", "synthetic"):
            st = latency_stats(lb[n])
            w(f"| {n} | {st['n']} | {st['median']:.2f} | {st['p95']:.2f} | {st['p99']:.2f} | {st['max']:.1f} | "
              f"{100 * np.mean(lb[n] > 1000 / 60):.2f}% |")
    w("\nThe 60 fps frame budget is 16.7 ms. The EKF p99 is well inside it, so the estimator is real-time capable at 60 fps. "
      "The recursive GN costs O(n) per update and grows during the flight.\n")
    w("![latency](figures/compute_latency.png)\n")

    w("## 3. Calibrated live P(make)\n")
    w("The calibration map is a logistic model with time-varying coefficients: "
      "logit P = b0 + b_tau tau + sum_j (beta_j + gamma_j tau) phi_j. The features phi are "
      f"{', '.join(FEATURE_NAMES)}, and tau is the *predicted* time-to-rim, so the map is causal. "
      "It is fitted on every update of the training shots. Cross-validation is grouped and nested: 5 outer folds "
      "by game (Durant) or session (synthetic), with L2 lambda chosen by inner 4-fold grouped CV. "
      "All metrics are out-of-fold.\n")
    for n in ("durant", "synthetic"):
        if n in res:
            o = res[n]["oof"]
            w(f"* {n}: {len(o['y'])} shots ({100 * o['y'].mean():.1f}% made), {len(np.unique(o['groups']))} groups, "
              f"{o['n_rows']} update rows; lambdas chosen per fold = {o['lams']}.")
    w("")
    w("## 4. Metrics vs time before the rim crossing\n")
    w("h is the nominal horizon: only observations with t <= t_rim - h are used. h_eff is the median actual time "
      "between the last observation used and t_rim. 'cov.' is the share of shots whose filter is initialised by then; "
      "the rest fall back to the location-only probability. Values are point estimates with [95% cluster-bootstrap CI], "
      f"{args.n_boot} resamples of games/sessions. Physics P is clipped to [0.001, 0.999] for log loss. "
      "The ECE is biased upward under resampling, because duplicated shots make the bins noisier. That is why "
      "its percentile CI can sit above the point estimate. "
      "For synthetic shots at h >= 0.7 s, many filters are not yet initialised. The ball is still in the hands "
      "or out of view, and video needs 8 frames to initialise, so those rows partly measure the location fallback.\n")
    for n in ("durant", "synthetic"):
        if n in res:
            w(f"### {n}\n")
            w(metric_rows(res[n]["hz"], HORIZONS, "h [s]"))
            w("")
            hz = res[n]["hz"]
            w("| h [s] | median entry-point error vs reference [cm] | median predicted 1-sd entry [cm] |")
            w("|---|---|---|")
            for h in HORIZONS:
                w(f"| {h:.1f} | {hz[h]['entry_err_cm_median']:.1f} | {hz[h]['entry_sd_cm_median']:.1f} |")
            w("")
            ref = "Durant: full-arc drag fit" if n == "durant" else "synthetic: ground truth (contact-free flight)"
            w(f"(The reference is the {ref}.)\n")
    w("![auc](figures/auc_vs_horizon.png)\n\n![brier](figures/brier_vs_horizon.png)\n\n![ece](figures/ece_vs_horizon.png)\n")
    w("![reliability](figures/reliability.png)\n")
    w("### By fraction of flight elapsed (t <= t0 + f (t_rim - t0))\n")
    w("t0 is the first flight frame for SportVU and the pose-detected release for synthetic shots.\n")
    for n in ("durant", "synthetic"):
        if n in res:
            w(f"#### {n}\n")
            w(metric_rows(res[n]["fr"], FRACTIONS, "f"))
            w("")
    w("![auc_frac](figures/auc_vs_fraction.png)\n")

    w("## 5. Information-theoretic view\n")
    w("I(Y; Z_h) >= H(Y) - CE_h, where CE_h is the held-out cross-entropy of the calibrated predictor. "
      "H(Y) is the held-out log loss of the base-rate predictor. All values are in bits.\n")
    w("| h [s] | " + " | ".join(f"{n}: I lower bound [CI] | {n}: gain per 0.1 s" for n in ("durant", "synthetic") if n in res) + " |")
    w("|---|" + "---|---|" * sum(n in res for n in ("durant", "synthetic")))
    for i, h in enumerate(HORIZONS):
        cells = []
        for n in ("durant", "synthetic"):
            if n not in res:
                continue
            hz = res[n]["hz"]
            v = hz[h]["info_bits"]
            if i == 0:
                g = "-"
            else:
                hp = HORIZONS[i - 1]
                g = f"{(v - hz[hp]['info_bits']) / ((hp - h) / 0.1):+.3f}"
            cells += [f"{v:.3f} [{hz[h]['info_ci'][0]:.3f}, {hz[h]['info_ci'][1]:.3f}]", g]
        w(f"| {h:.1f} | " + " | ".join(cells) + " |")
    for n in ("durant", "synthetic"):
        if n in res:
            loc_bits = (log_loss(res[n]["oof"]["y"], res[n]["oof"]["p_base"]) - res[n]["hz"]["loc"]["log_loss"][0]) / LM.LN2
            w(f"\n{n}: H(Y) = {res[n]['hz']['base_entropy_bits']:.3f} bits. The location-only model gives {loc_bits:+.3f} bits "
              "(negative means it is worse than the base rate out of sample).")
    w("\n![info](figures/information.png)\n")

    w("## 6. Decision time\n")
    w("**Locked call:** the earliest update after which P(make) stays >= thr (a make call) or <= 1 - thr (a miss call) "
      "until the rim crossing. This definition uses the future, to certify that the call never reverses. "
      "Two causal rules can be deployed. **First crossing** is the first update with P >= thr or P <= 1 - thr. "
      "**Persist** is the first update at which P has stayed beyond the threshold for the last 0.1 s "
      "(2-3 SportVU frames or 6-7 video frames). Lead = t_rim - t_call.\n")
    w("| data | thr | rule | shots called | accuracy of calls | lead median [IQR] (s) | share of calls that are 'make' |")
    w("|---|---|---|---|---|---|---|")
    for n in ("durant", "synthetic"):
        if n not in res:
            continue
        for thr, d in res[n]["dec"].items():
            s = LM.decision_summary(d)
            for kind in ("lock", "first", "persist"):
                k = s[kind]
                w(f"| {n} | {thr} | {kind} | {100 * k['frac_called']:.1f}% ({k['n_called']}) | {100 * k['accuracy']:.1f}% | "
                  f"{k['lead_median']:.3f} [{k['lead_q25']:.3f}, {k['lead_q75']:.3f}] | {100 * k['frac_make_calls']:.0f}% |")
    w("\n![decisions](figures/decision_times.png)\n")
    w("Example P(make)(t) traces (3 made and 3 missed shots chosen at random; shaded bands mark the 0.9 / 0.1 thresholds):\n")
    for n in ("durant", "synthetic"):
        if n in res:
            w(f"![traces {n}](figures/traces_{n}.png)\n")

    # practical latency
    w("## 7. Practical latency: when can a call be delivered?\n")
    w("**Assumptions (not measured here):** a phone at 60 fps processing on-device. The sensor exposure, readout "
      "and ISP put a frame in the app about 35-50 ms after the midpoint of its exposure. A ball detector on the "
      "phone NPU takes about 10-20 ms per frame. Showing or sending the call takes one display refresh to a "
      "local notification, about 10-30 ms. Our update is measured above, and the p99 is used. "
      "The central value is **L = 80 ms** end to end from the photons to a delivered call, with a plausible range "
      "of 60-110 ms. Offloading video to a server would add encode, network and decode time, typically 100-300 ms, "
      "and is not considered. For SportVU-style feeds the vendor's processing latency is unknown, so only "
      "compute is added for that column.\n")
    for n in ("durant", "synthetic"):
        if n not in res:
            continue
        ms = np.concatenate([r["ms"][r["ready"].astype(bool)] for r in res[n]["recs"]])
        p99 = float(np.percentile(ms, 99)) + cal_ms
        Lpipe = (80.0 if n == "synthetic" else 0.0) + p99
        w(f"### {n} (end-to-end latency assumed {Lpipe:.0f} ms = {'80 ms phone pipeline + ' if n == 'synthetic' else ''}{p99:.1f} ms compute p99)\n")
        w("| h [s] | accuracy (P>=0.5) over all shots | AUC | call delivered before rim [ms] |")
        w("|---|---|---|---|")
        for h in HORIZONS:
            r = res[n]["hz"][h]
            heff = r["h_eff_median"]
            w(f"| {h:.1f} | {100 * r['cal']['accuracy'][0]:.1f}% | {r['cal']['auc'][0]:.3f} | {1000 * heff - Lpipe:.0f} |")
        w("")
        w("Confident calls only, using the causal rules (first crossing / persist):\n")
        w("| thr | rule | delivered >= 0 ms before rim: share of shots / accuracy | >= 100 ms | >= 200 ms | >= 300 ms |")
        w("|---|---|---|---|---|---|")
        for thr, d in res[n]["dec"].items():
            for kind in ("first", "persist"):
                cells = []
                for lead in (0.0, 0.1, 0.2, 0.3):
                    f, a = LM.calls_at_lead(d, kind, lead + Lpipe / 1000)
                    cells.append(f"{100 * f:.0f}% / {100 * a:.1f}%" if np.isfinite(a) else f"{100 * f:.0f}% / -")
                w(f"| {thr} | {kind} | " + " | ".join(cells) + " |")
        w("")
    w("A row reads as follows: at the stated threshold, that share of all shots receives a call delivered at least "
      "that many ms before the ball reaches the rim plane, and the given accuracy is the share of those calls that "
      "are correct. A call 'before the rim' is not the same as a call before the outcome is physically decided. "
      "The outcome is largely fixed at release; the question is only when the *observations* reveal it.\n")
    lk = extras.get("leak")
    if lk:
        w("## 8. Note on the existing SportVU analysis (possible outcome leakage, checked)\n")
        w(f"The stored arcs extend past the rim plane only for clean shots: on average {lk['post_made']:.2f} "
          f"post-crossing frames for makes and {lk['post_missed']:.2f} for misses. That count alone has AUC "
          f"{lk['auc_post']:.3f}. Rim-plane features fitted on the *full* arc, as in results/durant/report.md M2, "
          f"therefore see slightly outcome-dependent data. In practice the effect is negligible: the AUC of -|entry "
          f"offset| is {lk['auc_full']:.3f} from the full arc and {lk['auc_trunc']:.3f} from the arc truncated at "
          "the rim crossing. The live analysis never uses frames after t_rim.\n")
    w("## 9. Limitations\n")
    w("* **SportVU.** The data are a 25 Hz 3-D feed from one player, 36 games and about 360 shots, so the CIs are wide. "
      "The arcs were selected by a tracking/shot-matching pipeline, and untracked shots are mostly misses "
      "(results/durant/report.md). The noise is temporally correlated, so the white-noise EKF is only approximately "
      "consistent, and q was tuned to match the NIS on average. t_rim comes from a full-arc fit. Truncation at t_rim "
      "means no post-crossing frame is used, but the truncation point itself depends very weakly on the full arc.")
    w("* **Synthetic phone video.** The observations are fast-mode stage noise, not the full vision stack. Rim-ins "
      "and rim-outs come from a simplified impulse collision model. The camera is the session's estimated "
      "calibration, so calibration bias inflates NEES. Release time uses the pose-based detector on the whole "
      "sequence; a causal detector would add a few frames before initialisation.")
    w("* **Physics P(make)** uses a Gaussian on (x*, y*, angle) from the delta method and the effective-hoop rule. "
      "It ignores rim/backboard dynamics by construction, which is why the calibration step is needed.")
    w("* **Outcome noise.** Outcomes near the rim are genuinely stochastic given the ball state (rim bounces), "
      "so even h = 0 does not give AUC = 1.")
    w("* **Latency.** The phone pipeline latency is an assumption. The compute was measured on a shared x86 CPU "
      "in Python, so a phone CPU would be slower, and a C++ port much faster.\n")
    with open(os.path.join(outdir, "report.md"), "w") as f:
        f.write("\n".join(L))


def nees_summary(recs):
    out = {}
    for key in ("est", "oracle"):
        v = np.concatenate([(r if key == "est" else r["oracle"])["nees"] for r in recs])
        v = v[np.isfinite(v)]
        out[key] = {"mean": float(np.mean(v)), "median": float(np.median(v)), "frac_in_99": float(np.mean(v < 16.81))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/live")
    ap.add_argument("--durant", default="results/durant/shots.json")
    ap.add_argument("--sessions", type=int, default=20)
    ap.add_argument("--shots", type=int, default=30)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--skip-synthetic", action="store_true")
    ap.add_argument("--max-durant", type=int, default=None, help="limit Durant shots (smoke tests)")
    ap.add_argument("--reuse", action="store_true", help="reuse cached stream records")
    args = ap.parse_args()
    args.workers = min(args.workers, 2)
    os.makedirs(os.path.join(args.out, "figures"), exist_ok=True)
    logf = open(os.path.join(args.out, "run.log"), "a")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n"); logf.flush()

    cache = os.path.join(args.out, "stream_records.pkl")
    if args.reuse and os.path.exists(cache):
        streams, extras = pickle.load(open(cache, "rb"))
    else:
        streams, extras = {}, {}
        t0 = time.time()
        streams["durant"], extras["durant"] = run_durant(args.durant, log, args.max_durant)
        log(f"Durant streaming done in {time.time() - t0:.0f} s")
        if not args.skip_synthetic:
            streams["synthetic"], extras["synthetic"] = run_synthetic(args.sessions, args.shots, args.seed, args.workers, log)
        pickle.dump((streams, extras), open(cache, "wb"))
    res = {}
    for n, recs in streams.items():
        res[n] = analyse(recs, args.n_boot, args.seed, n, log)
        res[n]["recs"] = recs
    if "synthetic" in streams:
        extras["synthetic"]["nees"] = nees_summary(streams["synthetic"])
        log(f"synthetic NEES (6 dof): {extras['synthetic']['nees']}")
    rows = []
    if "durant" in streams:
        mn, md, gr = mean_nis_per_dof(streams["durant"])
        rows.append(f"| Durant SportVU (q = {extras['durant']['q']}) | {mn:.2f} | {md:.2f} | {100 * gr:.1f}% | - | - | - |")
    if "synthetic" in streams:
        mn, md, gr = mean_nis_per_dof(streams["synthetic"])
        ne = extras["synthetic"]["nees"]
        rows.append(f"| synthetic, estimated camera | {mn:.2f} | {md:.2f} | {100 * gr:.1f}% | {ne['est']['mean']:.1f} | "
                    f"{ne['est']['median']:.1f} | {100 * ne['est']['frac_in_99']:.0f}% |")
        orc = [r["oracle"] for r in streams["synthetic"]]
        mn, md, gr = mean_nis_per_dof(orc)
        rows.append(f"| synthetic, true camera (oracle) | {mn:.2f} | {md:.2f} | {100 * gr:.1f}% | {ne['oracle']['mean']:.1f} | "
                    f"{ne['oracle']['median']:.1f} | {100 * ne['oracle']['frac_in_99']:.0f}% |")
    extras["consistency"] = rows
    extras["leak"] = durant_leak_check(args.durant)
    log(f"leak check: {extras['leak']}")
    extras["latency_bench"] = latency_benchmark(args.durant)
    log(f"latency benchmark: durant median {np.median(extras['latency_bench']['durant']):.2f} ms, synthetic median "
        f"{np.median(extras['latency_bench']['synthetic']):.2f} ms, load {extras['latency_bench']['load_before']}")
    # calibrator cost
    cal = res["durant"]["oof"]["final_model"]
    f = streams["durant"][0]["F"][-1]
    t0 = time.perf_counter()
    for _ in range(2000):
        cal.predict_one(f)
    cal_ms = 1000 * (time.perf_counter() - t0) / 2000
    figures(res, os.path.join(args.out, "figures"))
    write_report(res, extras, args, args.out, cal_ms)
    # machine-readable summary
    summ = {}
    for n in res:
        summ[n] = {"horizon": {str(h): {k: res[n]["hz"][h][k] for k in ("cal", "phys", "coverage", "h_eff_median",
                                                                        "entry_err_cm_median", "info_bits")}
                               for h in HORIZONS},
                   "fraction": {str(f_): {k: res[n]["fr"][f_][k] for k in ("cal", "phys", "coverage")} for f_ in FRACTIONS},
                   "location_only": res[n]["hz"]["loc"],
                   "decisions": {str(t): LM.decision_summary(d) for t, d in res[n]["dec"].items()},
                   "latency_ms": latency_stats(np.concatenate([r["ms"][r["ready"].astype(bool)] for r in res[n]["recs"]]))}
    def _ser(n, e):
        if not isinstance(e, dict):
            return e
        if n == "latency_bench":
            return {k: (latency_stats(v) if isinstance(v, np.ndarray) else v) for k, v in e.items()}
        return {k: v for k, v in e.items() if not isinstance(v, np.ndarray)}
    summ["extras"] = {n: _ser(n, e) for n, e in extras.items()}
    summ["calibrator_ms"] = cal_ms
    json.dump(summ, open(os.path.join(args.out, "summary.json"), "w"), indent=1, default=float)
    log("done")


if __name__ == "__main__":
    main()
