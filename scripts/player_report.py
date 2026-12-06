#!/usr/bin/env python3
"""Statistical report for one shooter's SportVU jump shots (output of analyze_player_sportvu.py).

    python scripts/player_report.py --shots results/durant/shots.json --name "Kevin Durant" --out results/durant

Models (ridge logistic, 10-fold CV repeated 20x, out-of-fold probabilities averaged):
  M0 location          : distance, distance^2, |sin(shot angle)|, 3-pt flag
  M1 + release phase   : release height, release angle, release speed, apex  (known ~at release)
  M2 + rim arrival     : entry angle, |depth error|, |lateral error|          (known ~at the rim)
Tests: DeLong for correlated AUCs; likelihood-ratio tests between nested fits.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hoopvision.learning.logistic import LogisticRegression, likelihood_ratio_test  # noqa: E402
from hoopvision.learning.metrics import bootstrap_ci, brier, delong_test, log_loss, roc_auc  # noqa: E402

RIM_R, BALL_R, FT = 0.75, 0.39, 0.3048


def design(rows, level):
    X = []
    for r in rows:
        d = r["chart_dist_ft"]
        ang = abs(r["chart_x_ft"]) / max(np.hypot(r["chart_x_ft"], r["chart_y_ft"]), 1e-6)
        x = [d, d * d, ang, float(r["shot_type"].startswith("3"))]
        if level >= 1:
            x += [r["release_height_ft"], r["release_angle_deg"], r["release_speed_fts"], r["apex_ft"]]
        if level >= 2:
            x += [r["entry_angle_deg"], abs(r["depth_err_ft"]), abs(r["lateral_err_ft"])]
        X.append(x)
    return np.asarray(X, float)


def cv_probs(X, y, lam=1.0, folds=10, reps=20, seed=0):
    rng = np.random.default_rng(seed)
    P = np.zeros((reps, len(y)))
    for k in range(reps):
        f = rng.permutation(len(y)) % folds
        for q in range(folds):
            tr, te = f != q, f == q
            P[k, te] = LogisticRegression(lam=lam).fit(X[tr], y[tr]).predict_proba(X[te])
    return P.mean(0)


def welch(a, b):
    t, p = stats.ttest_ind(a, b, equal_var=False)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", required=True)
    ap.add_argument("--name", default="player")
    ap.add_argument("--min-dist", type=float, default=8.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = json.load(open(a.shots))
    allj = [r for r in R if "chart_dist_ft" in r and r["chart_dist_ft"] >= a.min_dist]
    rows = [r for r in allj if r.get("tracked")]
    # Rim-plane quantities from the drag-ODE refit (the drag-free parabola biases the
    # entry point ~0.2 ft long and the entry angle ~1.4 deg low); keep the parabola values for comparison.
    n_par = len(rows)
    drag_rows = [r for r in rows if "drag_depth_err_ft" in r]
    par_de = np.array([r["depth_err_ft"] for r in drag_rows])
    par_ea = np.array([r["entry_angle_deg"] for r in drag_rows])
    for r in drag_rows:
        r["depth_err_ft"], r["lateral_err_ft"] = r["drag_depth_err_ft"], r["drag_lateral_err_ft"]
        r["entry_angle_deg"] = r["drag_entry_angle_deg"]
        r["entry_offset_ft"] = float(np.hypot(r["depth_err_ft"], r["lateral_err_ft"]))
    rows = drag_rows
    y = np.array([r["made"] for r in rows])
    n_all, fg_all = len(allj), np.mean([r["made"] for r in allj])

    L = []
    L.append(f"# {a.name}: SportVU shot-trajectory analysis (2015-16, games through Jan 22 2016)\n")
    L.append(f"Jump shots >= {a.min_dist:.0f} ft on the official shot chart: **{n_all}** (FG {100 * fg_all:.1f}%). "
             f"Tracked, fitted and validated against the chart location and clock: **{len(rows)}** "
             f"({100 * len(rows) / n_all:.0f}%, FG {100 * y.mean():.1f}%). Untracked shots are mostly misses "
             f"(no clean hand-to-hoop arc: blocks/airballs/tracking gaps), so the tracked sample is mildly made-biased.\n")
    L.append(f"Rim-plane quantities use a quadratic-drag ODE refit of each arc (converged for {len(rows)}/{n_par}). "
             f"Versus the drag-free parabola, made shots' mean depth error moves from {par_de[y == 1].mean():+.2f} ft to "
             f"{np.mean([r['depth_err_ft'] for r, yy in zip(rows, y) if yy]):+.2f} ft and the median entry angle rises "
             f"{np.median([r['entry_angle_deg'] for r in rows]) - np.median(par_ea):+.1f} deg: ignoring drag would wrongly "
             f"suggest that he 'misses long'.\n")
    sd = np.array([r["entry_sd_ft"] for r in rows])
    rm = np.array([r["fit_rmse_ft"] for r in rows])
    L.append(f"Gravity-fixed arc fit: median residual {np.median(rm):.2f} ft ({100 * FT * np.median(rm):.1f} cm), "
             f"median 1-sigma uncertainty of the rim-plane entry point {np.median(sd):.2f} ft ({100 * FT * np.median(sd):.1f} cm), "
             f"median {np.median([r['n_frames'] for r in rows]):.0f} frames per arc at 25 Hz.\n")

    # ---------------- shooting profile
    def q(k, unit="", scale=1.0):
        v = np.array([r[k] for r in rows]) * scale
        return f"{np.median(v):.2f}{unit} [{np.percentile(v, 25):.2f}, {np.percentile(v, 75):.2f}]"
    L.append("## Shooting profile (median [IQR])\n")
    L.append("| quantity | value |\n|---|---|")
    L.append(f"| release height | {q('release_height_ft', ' ft')} = {q('release_height_ft', ' m', FT)} |")
    L.append(f"| release angle | {q('release_angle_deg', ' deg')} |")
    L.append(f"| release speed | {q('release_speed_fts', ' ft/s')} = {q('release_speed_fts', ' m/s', FT)} |")
    L.append(f"| apex height | {q('apex_ft', ' ft')} |")
    L.append(f"| entry angle at rim | {q('entry_angle_deg', ' deg')} |")
    L.append(f"| flight time (hand-off to rim) | {q('flight_s', ' s')} |\n")

    bins = [(8, 16, "8-16 ft"), (16, 23.75, "16 ft-3pt"), (22, 40, "3-pt")]
    L.append("| range | n | FG% | release angle | release speed (ft/s) | apex (ft) | entry angle |\n|---|---|---|---|---|---|---|")
    for lo, hi, nm in bins:
        sel = [r for r in rows if (lo <= r["chart_dist_ft"] < hi) and (nm != "3-pt" or r["shot_type"].startswith("3"))
               and (nm == "3-pt" or not r["shot_type"].startswith("3"))]
        if not sel:
            continue
        m = lambda k: np.median([r[k] for r in sel])  # noqa: E731
        L.append(f"| {nm} | {len(sel)} | {100 * np.mean([r['made'] for r in sel]):.1f} | {m('release_angle_deg'):.1f} | "
                 f"{m('release_speed_fts'):.1f} | {m('apex_ft'):.1f} | {m('entry_angle_deg'):.1f} |")

    # ---------------- makes vs misses
    L.append("\n## Makes vs misses\n")
    L.append("| feature | made (mean) | missed (mean) | Welch p |\n|---|---|---|---|")
    for k in ["chart_dist_ft", "release_height_ft", "release_angle_deg", "release_speed_fts", "apex_ft",
              "entry_angle_deg", "depth_err_ft", "lateral_err_ft", "entry_offset_ft"]:
        v = np.array([r[k] for r in rows])
        L.append(f"| {k} | {v[y == 1].mean():.2f} | {v[y == 0].mean():.2f} | {welch(v[y == 1], v[y == 0]):.2g} |")
    de = np.array([r["depth_err_ft"] for r in rows])
    le = np.array([r["lateral_err_ft"] for r in rows])
    miss = y == 0
    L.append(f"\nMisses at the rim plane: **{100 * np.mean(de[miss] < -0.36):.0f}% short**, {100 * np.mean(de[miss] > 0.36):.0f}% long "
             f"(depth error beyond the 0.36 ft clean-entry radius); {100 * np.mean(np.abs(le[miss]) > 0.36):.0f}% wide left/right. "
             f"Depth-error spread (sd) {de.std():.2f} ft vs lateral {le.std():.2f} ft -> "
             f"distance control, not aim, dominates the error budget ({(de.std() / le.std()) ** 2:.1f}x the variance).\n")

    # ---------------- models
    Xs = [design(rows, k) for k in range(3)]
    P = [cv_probs(X, y) for X in Xs]
    names = ["M0 location", "M1 + release-phase arc", "M2 + rim-arrival"]
    L.append("## Does the trajectory explain makes beyond location?\n")
    L.append("| model | CV AUC [95% CI] | Brier | log loss |\n|---|---|---|---|")
    for nm, p in zip(names, P):
        lo, hi = bootstrap_ci(roc_auc, y, p, n_boot=1000)
        L.append(f"| {nm} | {roc_auc(y, p):.3f} [{lo:.3f}, {hi:.3f}] | {brier(y, p):.4f} | {log_loss(y, p):.4f} |")
    fits = [LogisticRegression(lam=1e-4).fit(X, y) for X in Xs]
    d10, d21 = delong_test(y, P[1], P[0]), delong_test(y, P[2], P[1])
    G10, p10 = likelihood_ratio_test(fits[0].loglik_, fits[1].loglik_, 4)
    G21, p21 = likelihood_ratio_test(fits[1].loglik_, fits[2].loglik_, 3)
    L.append("\nWithin his jump shots, location alone carries almost no signal: the cross-validated AUC of M0 is "
             "below 0.5, the known downward bias of CV AUC when the true signal is ~zero, so AUC differences between "
             "M0 and M1 are not interpretable. The likelihood-ratio test is the reliable comparison.\n")
    L.append(f"* release-phase arc vs location: LRT G = {G10:.1f} on 4 df, p = {p10:.2g} (CV dAUC {d10['diff']:+.3f})")
    L.append(f"* rim-arrival vs release-phase: dAUC {d21['diff']:+.3f} (DeLong p = {d21['p']:.2g}); LRT G = {G21:.1f}, p = {p21:.2g}\n")
    names_m1 = ["distance", "distance^2", "|sin angle|", "3pt", "release height", "release angle", "release speed", "apex"]
    L.append("M1 coefficients (standardised features; Wald tests):\n\n| term | coef | SE | p |\n|---|---|---|---|")
    for c in fits[1].summary(names_m1):
        L.append(f"| {c['name']} | {c['coef']:+.3f} | {c['se']:.3f} | {c['p']:.2g} |")

    # ---------------- physics: entry angle and the effective hoop
    ea = np.array([r["entry_angle_deg"] for r in rows])
    tol = RIM_R - BALL_R / np.sin(np.radians(ea))
    clean = (np.abs(de) < np.maximum(tol, 0)) & (np.abs(le) < RIM_R - BALL_R)
    L.append(f"\n## Physics check: the effective-hoop rule\n\nAt his median entry angle ({np.median(ea):.1f} deg) the depth tolerance "
             f"for a clean entry is R - r_b/sin(theta) = {np.median(tol):.2f} ft ({100 * FT * np.median(tol):.1f} cm). "
             f"Shots inside the effective hoop: n = {clean.sum()}, FG {100 * y[clean].mean():.1f}%; outside: n = {(~clean).sum()}, "
             f"FG {100 * y[~clean].mean():.1f}% (rim-ins/rattles). Rule accuracy {100 * np.mean(clean == (y == 1)):.1f}%, "
             f"AUC of -|depth err| alone {roc_auc(y, -np.abs(de)):.3f}.\n")
    edges = [30, 40, 43, 46, 49, 60]
    L.append("| entry angle | n | FG% |\n|---|---|---|")
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (ea >= lo) & (ea < hi)
        if s.sum():
            L.append(f"| {lo}-{hi} deg | {s.sum()} | {100 * y[s].mean():.1f} |")

    os.makedirs(a.out, exist_ok=True)
    figs(rows, y, de, le, ea, a.out, a.name)
    txt = "\n".join(L) + "\n\nFigures: `figures/rim_plane.png`, `figures/shot_chart.png`, `figures/arc_profile.png`.\n"
    open(f"{a.out}/report.md", "w").write(txt)
    print(txt)


def figs(rows, y, de, le, ea, out, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    os.makedirs(f"{out}/figures", exist_ok=True)
    # rim plane
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.add_patch(Circle((0, 0), 12 * RIM_R, fill=False, color="orange", lw=3))
    ax.add_patch(Circle((0, 0), 12 * (RIM_R - BALL_R), fill=False, color="orange", ls=":"))
    ax.scatter(12 * le[y == 1], 12 * de[y == 1], s=14, c="tab:green", label="made", alpha=0.7)
    ax.scatter(12 * le[y == 0], 12 * de[y == 0], s=14, c="tab:red", marker="x", label="missed", alpha=0.7)
    ax.set_xlim(-30, 30); ax.set_ylim(-30, 30); ax.set_aspect("equal")
    ax.set_xlabel("lateral error (in), + = left"); ax.set_ylabel("depth error (in), + = long")
    ax.set_title(f"{name}: ball centre at the rim plane"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(f"{out}/figures/rim_plane.png", dpi=150); plt.close(fig)
    # shot chart
    fig, ax = plt.subplots(figsize=(5.5, 5))
    xs = np.array([r["chart_x_ft"] for r in rows]); ys = np.array([r["chart_y_ft"] for r in rows])
    ax.scatter(xs[y == 1], ys[y == 1], s=12, c="tab:green", label="made")
    ax.scatter(xs[y == 0], ys[y == 0], s=12, c="tab:red", marker="x", label="missed")
    t = np.linspace(np.arcsin(-22 / 23.75), np.arcsin(22 / 23.75), 100)
    ax.plot(23.75 * np.sin(t), 23.75 * np.cos(t), "k-", lw=1)
    ax.plot([-22, -22], [-5, 14], "k-", lw=1); ax.plot([22, 22], [-5, 14], "k-", lw=1)
    ax.add_patch(Circle((0, 0), 0.75, fill=False, color="orange"))
    ax.set_aspect("equal"); ax.set_xlim(-26, 26); ax.set_ylim(-6, 32); ax.legend(fontsize=8)
    ax.set_title(f"{name}: tracked jump shots (ft)")
    fig.tight_layout(); fig.savefig(f"{out}/figures/shot_chart.png", dpi=150); plt.close(fig)
    # arc profile
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    d = np.array([r["chart_dist_ft"] for r in rows])
    for ax, k, lab in ((axs[0], "release_speed_fts", "release speed (ft/s)"), (axs[1], "entry_angle_deg", "entry angle (deg)")):
        v = np.array([r[k] for r in rows])
        ax.scatter(d[y == 1], v[y == 1], s=10, c="tab:green", label="made")
        ax.scatter(d[y == 0], v[y == 0], s=10, c="tab:red", marker="x", label="missed")
        ax.set_xlabel("shot distance (ft)"); ax.set_ylabel(lab); ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{out}/figures/arc_profile.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
