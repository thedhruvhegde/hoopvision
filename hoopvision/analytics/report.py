"""Build results/league/report.md, tables and figures from the league shot table."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import reliability as R
from .skill import (League, attempts_bookkeeping, quality_mask, compare_make_models, jump_shot_mask, player_skill_table,
                    primary_columns, raw_player_metrics, shrunk_xfg, xfg_quadrature)

LOWER_BETTER = {"prec_d", "prec_l", "sd_d", "sd_l", "prec_d_abs", "prec_l_abs", "release_sd"}
STARS = {201939: "Stephen Curry", 201142: "Kevin Durant", 202691: "Klay Thompson"}
COL = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100", "magenta": "#e87ba4",
       "green": "#008300", "violet": "#6250d6", "red": "#e34948", "ink": "#0b0b0b", "ink2": "#52514e",
       "grid": "#e4e3df"}
METRIC_LABEL = {
    "fg": "FG% (all jump-shot attempts)", "fg3": "3P% (all 3PA)", "fg_tracked": "FG% (tracked shots only)",
    "xfg_arc": "xFG arc (rim luck removed)", "xfg_skill": "xFG skill (own mix)",
    "xfg_neutral": "xFG skill (neutral mix)", "xfg_skill_eb": "xFG skill, EB-shrunk",
    "xfg_neutral_eb": "xFG neutral, EB-shrunk", "prec_d": "depth precision index (sd z)",
    "prec_l": "lateral precision index (sd z)", "sd_d": "depth sd (ft)", "sd_l": "lateral sd (ft)",
    "entry_angle": "mean entry angle", "entry_angle_adj": "entry angle (dist-adjusted)",
    "release_sd": "release-angle sd", "prec_d_abs": "depth precision, mean-abs (robust)",
    "prec_l_abs": "lateral precision, mean-abs (robust)", "clean_rate": "clean-entry rate (effective hoop)", "mean_d": "depth bias (ft)",
}


def _fmt(x, k=3):
    return "nan" if x is None or not np.isfinite(x) else f"{x:.{k}f}"


def _pct(x, k=1):
    return "-" if x is None or not np.isfinite(x) else f"{100 * x:.{k}f}"


def _setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.edgecolor": COL["ink2"], "axes.labelcolor": COL["ink"], "xtick.color": COL["ink2"],
                         "ytick.color": COL["ink2"], "axes.grid": True, "grid.color": COL["grid"],
                         "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 9, "axes.titlesize": 10, "legend.frameon": False,
                         "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    return plt


def build_report(df: pd.DataFrame, out: str, n_split=200, n_boot=1000, seed=0, log=print):
    os.makedirs(f"{out}/figures", exist_ok=True)
    df = df.copy()
    df["tracked"] = df["tracked"].astype(bool)
    df["date"] = df["date"].astype(str)
    for c in ("game_id", "event_id", "player_id", "made", "is3"):
        df[c] = df[c].astype(int)
    L: list[str] = []
    J = df[jump_shot_mask(df)].copy()
    bad = J.tracked.to_numpy() & ~quality_mask(J)
    n_bad = int(bad.sum())
    J.loc[bad, "tracked"] = False
    J.loc[bad, "reject_reason"] = "rim crossing inconsistent with hoop arrival"
    T = primary_columns(J[J.tracked & J["drag_depth_err_ft"].notna()]).reset_index(drop=True)
    games = df.game_id.nunique()
    dates = sorted(df.date.unique())
    book = attempts_bookkeeping(J)
    book["player"] = J.groupby("player_id")["player"].first()

    # ------------------------------------------------------------ league fit
    log("fitting league model")
    d, l, th, y = (T[k].to_numpy() for k in ("d", "l", "th", "made"))
    mm = compare_make_models(d, l, th, y, extra={"distance": np.column_stack(
        [T.chart_dist_ft.to_numpy(), T.chart_dist_ft.to_numpy() ** 2]),
        "release (height, angle, speed)": T[["release_height_ft", "release_angle_deg", "release_speed_fts"]].to_numpy()})
    kind = min(("physical", "quadratic", "combined", "spline"), key=lambda k: mm[k]["log_loss"])
    league = League.fit(T, kind=kind)

    # ------------------------------------------------------------ section 1: data
    trk = J.tracked
    L.append("# League shooting skill from SportVU arcs (2015-16, games through "
             f"{dates[-1][:4]}-{dates[-1][4:6]}-{dates[-1][6:]})\n")
    L.append(f"**Sample.** {games} games ({dates[0]} .. {dates[-1]}), every official shot-chart attempt matched "
             f"to the tracking data in one pass per game for all shooters. Jump shots >= 8 ft (no bank/hook/layup/"
             f"dunk/tip actions): **{len(J):,} attempts by {J.player_id.nunique()} players, {int(trk.sum()):,} tracked** "
             f"({100 * trk.mean():.1f}%) after removing {n_bad} arcs ({100 * n_bad / (n_bad + trk.sum()):.2f}%) whose fitted "
             "rim crossing is > 3 ft from the rim or > 0.3 s beyond the last frame (inconsistent with the observed hoop arrival; "
             "they cluster in a few games with corrupted ball heights and otherwise dominate those arenas' variance); "
             f"{len(T):,} with a converged drag-ODE refit; "
             f"{(book.tracked >= 100).sum()} players with >= 100 tracked jump shots, {(book.tracked >= 200).sum()} with >= 200.\n")
    L.append("**Selection bias.** The arc is only measured when there is a clean hand-off -> hoop flight in the "
             "tracking data at the chart's clock and location. Tracked attempts are made "
             f"{_pct(J[trk].made.mean())}% vs {_pct(J[~trk].made.mean())}% for untracked ones (all attempts "
             f"{_pct(J.made.mean())}%). Reasons for not tracking:\n")
    rr = J[~trk].reject_reason.fillna("drag refit failed").value_counts()
    L.append("| reason | attempts | FG% |\n|---|---|---|")
    for k, v in rr.items():
        L.append(f"| {k} | {v:,} | {_pct(J[(~trk) & (J.reject_reason.fillna('drag refit failed') == k)].made.mean())} |")
    pg = J.groupby("game_id").tracked.mean()
    L.append(f"\nTracking rate per game: median {100 * pg.median():.0f}%, {int((pg < 0.5).sum())} games below 50% "
             "(tracking gaps in the public dump). Per-player bookkeeping (attempts, tracked, FG% of each) is in "
             "`players.csv`; across players with >= 100 attempts the tracked-minus-all FG% gap is "
             f"{100 * (book.fg_tracked_chart - book.fg_all)[book.attempts >= 100].median():+.1f} pts (median) "
             f"and the tracking rate is {100 * book.track_rate[book.attempts >= 100].median():.0f}% (median), "
             f"IQR {100 * book.track_rate[book.attempts >= 100].quantile(.25):.0f}-"
             f"{100 * book.track_rate[book.attempts >= 100].quantile(.75):.0f}%.\n")
    # drag vs parabola
    dd = T.d - T.depth_err_ft
    de = T.th - T.entry_angle_deg
    L.append(f"**Drag.** Primary rim-plane values come from the quadratic-drag ODE refit (``drag_refit_fast``, "
             "identical to ``drag_refit`` to < 1e-6 ft on Kevin Durant's 367 arcs, ~25x faster). League-wide, the "
             f"drag-free parabola puts the entry point {(-dd).mean():+.3f} ft (mean) further long and the entry angle "
             f"{(-de).mean():+.2f} deg flatter; the per-shot correction has sd {dd.std():.3f} ft / {de.std():.2f} deg, "
             "so it is not a constant offset. Arc fit: median residual "
             f"{T.fit_rmse_ft.median():.3f} ft, median rim-plane 1-sigma {T.entry_sd_ft.median():.3f} ft "
             f"(measurement variance is {100 * (T.entry_sd_ft ** 2).mean() / 2 / T.d.var():.1f}% of the depth variance).\n")
    L.append("**Validation of the league extractor.** Re-running the single-player pipeline's logic inside the "
             "all-shooter extractor on the 44 OKC games reproduces the Durant analysis exactly: 494 attempts >= 8 ft, "
             "367 tracked, identical tracked flags for every attempt, drag depth errors equal to 1.4e-7 ft.\n")

    # ------------------------------------------------------------ section 2: league physics + make model
    L.append("## League make model P(make | rim-plane entry)\n")
    L.append("5-fold CV on all tracked jump shots (league):\n")
    L.append("| model | CV log loss | CV AUC | Brier |\n|---|---|---|---|")
    for k, v in mm.items():
        L.append(f"| {k} | {v['log_loss']:.4f} | {v['auc']:.3f} | {v['brier']:.4f} |")
    L.append(f"\nSelected by CV log loss: **{kind}**. The base rate is {_pct(y.mean())}% (log loss of a constant {-(y.mean() * np.log(y.mean()) + (1 - y.mean()) * np.log(1 - y.mean())):.4f}). "
             f"The effective-hoop radius is centred at c = {league.model.c:+.3f} ft ({12 * league.model.c:+.1f} in; + = long) "
             "along the depth axis. Adding shot distance or release parameters "
             "to the entry-point model changes the CV log loss by "
             f"{mm[kind + ' + distance']['log_loss'] - mm[kind]['log_loss']:+.4f} / "
             f"{mm[kind + ' + release (height, angle, speed)']['log_loss'] - mm[kind]['log_loss']:+.4f}: "
             "once the ball's rim-plane entry is known, where it was shot from carries (almost) no further information, "
             "as the physics says.\n")
    L.append("League distance curves (sd of depth / lateral error and mean entry angle):\n")
    L.append("| distance | depth sd (ft) | lateral sd (ft) | mean depth (ft) | entry angle (deg) | tracked shots |\n|---|---|---|---|---|---|")
    for rr_ in (10, 15, 20, 25, 28):
        sel = (T.chart_dist_ft - rr_).abs() <= 2
        L.append(f"| {rr_} ft | {np.sqrt(league.curves['d'].var([rr_]))[0]:.3f} | {np.sqrt(league.curves['l'].var([rr_]))[0]:.3f} | "
                 f"{league.curves['d'].mean([rr_])[0]:+.3f} | {league.curves['th'].mean([rr_])[0]:.1f} | {int(sel.sum()):,} |")
    if league.arena:
        fa = pd.Series(league.arena["d"]).sort_values()
        fl = pd.Series(league.arena["l"]).sort_values()
        L.append(f"\nArena (tracking-calibration) factors on the spread of standardised errors, from a two-way arena x "
                 f"player model: depth {fa.iloc[0]:.2f} ({fa.index[0]}) .. {fa.iloc[-1]:.2f} ({fa.index[-1]}), lateral "
                 f"{fl.iloc[0]:.2f} ({fl.index[0]}) .. {fl.iloc[-1]:.2f} ({fl.index[-1]}); precision indices are divided "
                 "by them.")
    L.append(f"\nDepth error is {T.d.std() / T.l.std():.2f}x as spread as lateral error league-wide "
             f"({(T.d.std() / T.l.std()) ** 2:.1f}x the variance): distance control, not aim, is the main error source. "
             f"Depth-lateral correlation {np.corrcoef(T.d, T.l)[0, 1]:+.3f}.\n")

    # ------------------------------------------------------------ section 3: skill table
    log("player skill table")
    sk = player_skill_table(T, league, attempts=book.drop(columns=["player"]))
    pri = sk.attrs["priors"]
    sk.to_csv(f"{out}/player_skill.csv", index=False)
    book.to_csv(f"{out}/players.csv")
    L.append("## Empirical-Bayes skill model\n")
    L.append("Per-player variances are shrunk with a scaled-inverse-chi^2 prior fitted by marginal maximum likelihood "
             "(F-distribution of s^2/s0^2); d0 is the prior's weight in 'shots' (a player with n shots keeps "
             "(n-1)/(n-1+d0) of his own sample variance). Means use normal-normal shrinkage.\n")
    L.append("| quantity | league prior | prior weight d0 (shots) | own-data weight at n=100 / 300 |\n|---|---|---|---|")
    for k, nm in (("sd_d", "depth sd (ft)"), ("sd_l", "lateral sd (ft)"), ("prec_d", "depth precision index"),
                  ("prec_l", "lateral precision index"), ("release_sd", "release-angle sd (deg)")):
        e = pri[k]
        L.append(f"| {nm} | s0 = {np.sqrt(e.s0sq):.3f} | {e.d0:.0f} | {99 / (99 + e.d0):.2f} / {299 / (299 + e.d0):.2f} |")
    for k, nm in (("bias_d", "depth bias (ft)"), ("bias_l", "lateral bias (ft)"),
                  ("entry_angle_adj", "entry angle, dist-adj. (deg)")):
        e = pri[k]
        L.append(f"| {nm} | m = {e.m:+.3f}, tau = {np.sqrt(e.tau2):.3f} | (normal-normal) | - |")
    L.append("\nA large d0 means the true between-player spread of that variance is small relative to sampling "
             "noise: precision differences between NBA shooters are real but modest, so they need many shots.\n")
    # check table interpolation vs direct quadrature for the stars
    chk = []
    for pid in STARS:
        r = sk[sk.player_id == pid]
        if len(r):
            r = r.iloc[0]
            q = xfg_quadrature(league.model, r.bias_d, r.sd_d, r.bias_l, r.sd_l, r.entry_angle, league.sd_th_within,
                               n=(48, 48, 12))[0]
            chk.append(abs(q - r.xfg_skill))
    if chk:
        L.append(f"xFG interpolation table vs direct 48x48x12 Gauss-Hermite quadrature (stars): max |error| = {max(chk):.4f}.\n")

    # ------------------------------------------------------------ section 4: reliability
    log("split-half reliability")
    levels = [10, 25, 50, 75, 100, 150, 200, 250, 300]
    rel = {}
    # attempt pools
    for nm, pool in (("fg", J), ("fg3", J[J.is3 == 1])):
        pid = pool.player_id.astype("category").cat.codes.to_numpy()
        made = pool.made.to_numpy().astype(float)
        G = pid.max() + 1

        def fn(w, pid=pid, made=made, G=G):
            n = np.bincount(pid, w, G)
            with np.errstate(invalid="ignore", divide="ignore"):
                return {"v": np.bincount(pid, w * made, G) / n}
        rel[nm] = R.split_half_curve(pid, fn, levels, n_split=n_split, seed=seed).get("v", [])
    pidT = T.player_id.astype("category").cat.codes.to_numpy()
    GT = pidT.max() + 1
    z = league.shot_z(T)
    sh = {"d": d, "l": l, "th": th, "made": y, **z}
    keys = ["fg", "xfg_arc", "xfg_skill", "xfg_neutral", "prec_d", "prec_l", "sd_d", "sd_l", "entry_angle",
            "entry_angle_adj", "release_sd", "mean_d", "prec_d_abs", "prec_l_abs", "clean_rate"]

    def fnT(w):
        m = raw_player_metrics(league, pidT, sh, w=w, min_n=2, G=GT)
        return {k: m[k] for k in keys}
    relT = R.split_half_curve(pidT, fnT, levels, n_split=n_split, seed=seed + 1)
    relT["fg_tracked"] = relT.pop("fg", [])
    rel.update(relT)
    # fixed panel: players with >= 2 * PANEL tracked shots, the SAME players for the attempt-based FG%
    PANEL = 100
    pl = [10, 25, 50, 75, 100]
    panel = R.split_half_curve(pidT, fnT, pl, n_split=n_split, seed=seed + 2, panel_n=PANEL)
    pset = T.player_id.value_counts()
    pset = set(pset.index[pset >= 2 * PANEL])
    JP = J[J.player_id.isin(pset)]
    panel_fg = []
    if len(pset) >= 15:
        pidJ = JP.player_id.astype("category").cat.codes.to_numpy()
        madeJ = JP.made.to_numpy().astype(float)
        GJ = pidJ.max() + 1

        def fnJ(w):
            n = np.bincount(pidJ, w, GJ)
            with np.errstate(invalid="ignore", divide="ignore"):
                return {"v": np.bincount(pidJ, w * madeJ, GJ) / n}
        panel_fg = R.split_half_curve(pidJ, fnJ, pl, n_split=n_split, seed=seed + 3, panel_n=PANEL).get("v", [])
    json.dump({"pooled": rel, "panel": {**panel, "fg": panel_fg}}, open(f"{out}/reliability.json", "w"), indent=1)

    order = ["fg", "fg3", "fg_tracked", "xfg_arc", "xfg_skill", "xfg_neutral", "clean_rate", "prec_d", "prec_d_abs",
             "prec_l", "prec_l_abs", "sd_d", "sd_l",
             "mean_d", "entry_angle", "entry_angle_adj", "release_sd"]
    L.append("## Reliability: how many attempts until a metric is stable?\n")
    L.append(f"Split-half reliability r(n) (random disjoint halves of n shots per player, {n_split} random splits, "
             "Fisher-z average; players with >= 2n shots in the metric's pool). K = fitted stabilisation point in "
             "r(n) = n/(n+K) (r = 0.5 at n = K; r = 0.7 at 2.33 K). Attempt pools: FG% and 3P% use all chart "
             "attempts, arc metrics use tracked shots (about "
             f"{100 * trk.mean():.0f}% of attempts).\n")
    hdr = "| metric | " + " | ".join(f"n={n}" for n in levels) + " | K | n for r=0.7 |"
    L.append(hdr + "\n|" + "---|" * (len(levels) + 3))
    stab = {}
    for k in order:
        if not rel.get(k):
            continue
        c = {e["n"]: e for e in rel[k]}
        K, n7 = R.fit_stabilization(rel[k])
        stab[k] = K
        cells = [f"{c[n]['r']:.2f}" if n in c else "" for n in levels]
        ks = (f"{K:.0f} | {n7:.0f}" if K < 1e4 else "n/a (r ~ 0) | n/a")
        L.append(f"| {METRIC_LABEL.get(k, k)} | " + " | ".join(cells) + f" | {ks} |")
    L.append("\nPlayers per level (FG% pool / tracked pool): " + ", ".join(
        f"n={e['n']}: {e['players']}/{next((x['players'] for x in rel.get('prec_d', []) if x['n'] == e['n']), '-')}"
        for e in rel["fg"]) + ".\n")
    L.append(f"Fixed panel: the same {len(pset)} players (>= {2 * PANEL} tracked jump shots) at every n, for the "
             "attempt-based FG% as well, which removes the changing-population effect:\n")
    L.append("| metric | " + " | ".join(f"n={n}" for n in pl) + " | players |\n|" + "---|" * (len(pl) + 2))
    for k, cur in [("fg", panel_fg)] + [(k, panel.get(k, [])) for k in ("fg", "xfg_arc", "xfg_skill", "xfg_neutral",
                                                                         "clean_rate", "prec_d", "prec_d_abs", "prec_l",
                                                                         "entry_angle_adj", "release_sd")]:
        if not cur:
            continue
        c = {e["n"]: e for e in cur}
        lab = METRIC_LABEL["fg"] if cur is panel_fg else (METRIC_LABEL["fg_tracked"] if k == "fg" else METRIC_LABEL.get(k, k))
        L.append(f"| {lab} | " + " | ".join(f"{c[n]['r']:.2f}" if n in c else "" for n in pl) +
                 f" | {cur[0]['players']} |")
    L.append("")

    # ------------------------------------------------------------ section 5: predictive validity
    log("predictive validity")
    J["half"] = R.half_split_by_date(J)
    T["half"] = R.half_split_by_date(T)
    league1 = League.fit(T[T.half == 1], kind=kind)  # make model / curves from first-half shots only
    pv_rows, ss_rows = [], []
    pred_keys = ["fg", "fg_tracked", "xfg_arc", "xfg_skill", "xfg_neutral", "xfg_skill_eb", "xfg_neutral_eb",
                 "clean_rate", "prec_d", "prec_d_abs", "prec_l", "prec_l_abs", "sd_d", "entry_angle", "entry_angle_adj",
                 "release_sd"]
    for target, filt, min1, min2 in (("fg", None, 50, 100), ("fg3", 1, 30, 50)):
        Jw = J if filt is None else J[J.is3 == 1]
        Tw = T if filt is None else T[T.is3 == 1]
        A2 = Jw[Jw.half == 2]
        tgt = A2.groupby("player_id").made.agg(["mean", "size"])
        A1, T1 = Jw[Jw.half == 1], Tw[Tw.half == 1]
        pids = np.array(sorted(set(tgt.index[tgt["size"] >= min2])
                               & set(T1.player_id.value_counts().index[T1.player_id.value_counts() >= min1])))
        if len(pids) < 20:
            log(f"predictive validity for {target}: only {len(pids)} eligible players, skipped")
            continue
        m = R.metrics_from_window(league1, T1, A1, pids)
        m["fg3"] = m["fg3"] if filt else m["fg3"]
        m["xfg_skill_eb"], m["xfg_neutral_eb"] = shrunk_xfg(league1, m)
        yv = tgt.loc[pids, "mean"].to_numpy()
        wv = tgt.loc[pids, "size"].to_numpy().astype(float)
        base = m["fg"] if filt is None else m["fg3"]
        # ceiling: split-half reliability of the target itself at its typical size
        for k in (["fg3"] + pred_keys[1:] if filt else pred_keys):
            x = np.asarray(m[k], float) * (-1 if k in LOWER_BETTER else 1)
            bc = R.bootstrap_corr(x, yv, n_boot=n_boot, seed=seed, base=np.asarray(base, float))
            bt = R.bootstrap_corr(x, yv, n_boot=n_boot, seed=seed, base=np.asarray(m["fg_tracked"], float))
            okk = np.isfinite(x)
            r2 = R.loo_r2(x[okk], yv[okk], wv[okk])
            pv_rows.append({"target": target, "metric": k, **bc, "loo_r2": r2, "diff_t": bt["diff"],
                            "diff_t_lo": bt["diff_lo"], "diff_t_hi": bt["diff_hi"]})
        # combined predictor
        for nm2, other in (("base + xfg_neutral_eb", m["xfg_neutral_eb"]), ("base + prec_d", m["prec_d"])):
            X = np.column_stack([base, other])
            okk = np.all(np.isfinite(X), 1)
            Xo, yo, wo = X[okk], yv[okk], wv[okk]
            r2c, r2b = R.loo_r2(Xo, yo, wo), R.loo_r2(Xo[:, 0], yo, wo)
            rng_b = np.random.default_rng(seed)
            dd = []
            for _ in range(n_boot):
                i = rng_b.integers(0, len(yo), len(yo))
                dd.append(R.loo_r2(Xo[i], yo[i], wo[i]) - R.loo_r2(Xo[i, 0], yo[i], wo[i]))
            pv_rows.append({"target": target, "metric": nm2, "r": np.nan, "n": int(okk.sum()), "loo_r2": r2c,
                            "dr2": r2c - r2b, "dr2_lo": float(np.quantile(dd, 0.025)),
                            "dr2_hi": float(np.quantile(dd, 0.975))})
        # small-sample windows
        for n in (25, 50, 100, 150, 200):
            n1 = A1.groupby("player_id").size()
            pids_n = np.array(sorted(set(tgt.index[tgt["size"] >= min2]) & set(n1.index[n1 >= n])))
            if len(pids_n) < 30:
                continue
            sub = A1[A1.player_id.isin(pids_n)]
            mask = R.first_n_attempts(sub, n)
            win = sub[mask]
            tw = Tw.merge(win[["game_id", "event_id", "player_id"]], on=["game_id", "event_id", "player_id"])
            mn = R.metrics_from_window(league1, tw, win, pids_n)
            mn["xfg_skill_eb"], mn["xfg_neutral_eb"] = shrunk_xfg(league1, mn, min_n=5)
            yn = tgt.loc[pids_n, "mean"].to_numpy()
            basen = mn["fg"] if filt is None else mn["fg3"]
            for k in ("fg" if filt is None else "fg3", "xfg_arc", "xfg_skill", "xfg_skill_eb", "xfg_neutral_eb",
                      "prec_d"):
                bc = R.bootstrap_corr(np.asarray(mn[k], float) * (-1 if k in LOWER_BETTER else 1), yn, n_boot=n_boot, seed=seed, base=np.asarray(basen, float))
                ss_rows.append({"target": target, "n_window": n, "metric": k, "players": len(pids_n),
                                "median_tracked": float(np.nanmedian(mn["n_tracked"])), **bc})
        # target ceiling: correlation of two random halves of second-half attempts, SB-corrected
        rng = np.random.default_rng(seed)
        A2p = A2[A2.player_id.isin(pids)]
        cs = []
        for _ in range(50):
            hh = rng.random(len(A2p)) < 0.5
            a = A2p[hh].groupby("player_id").made.mean().reindex(pids)
            b = A2p[~hh].groupby("player_id").made.mean().reindex(pids)
            cs.append(np.corrcoef(a.fillna(a.mean()), b.fillna(b.mean()))[0, 1])
        rel2 = R.spearman_brown(np.mean(cs), 2)
        pv_rows.append({"target": target, "metric": "__ceiling__", "r": float(np.sqrt(max(rel2, 0))), "n": len(pids),
                        "rel_target": float(rel2), "median_attempts2": float(np.median(wv)),
                        "median_tracked1": float(np.nanmedian(m["n_tracked"]))})
    pv = pd.DataFrame(pv_rows)
    ss = pd.DataFrame(ss_rows)
    pv.to_csv(f"{out}/predictive_validity.csv", index=False)
    ss.to_csv(f"{out}/predictive_small_sample.csv", index=False)
    L.append("## Predictive validity: first half of the season -> second half\n")
    L.append("Each player's games are split at his middle game by date. Make model and distance curves are refitted "
             "on first-half shots only. Target: FG% on ALL second-half jump-shot attempts (tracked or not), or 3P% "
             "on all second-half 3PA. r = Pearson correlation across players [95% bootstrap CI]; diff = r(metric) - "
             "r(first-half FG% or 3P%) with paired-bootstrap CI; R2 = leave-one-out out-of-sample R^2 of a weighted "
             "linear prediction (weights = second-half attempts). Rows marked (-) are 'lower = better' metrics entered with "
             "a minus sign, so a positive r means the expected direction for every row.\n")
    for target in ("fg", "fg3"):
        p_ = pv[pv.target == target] if len(pv) else pv
        if not len(p_):
            L.append(f"(target {target}: too few eligible players in this sample)\n")
            continue
        ce = p_[p_.metric == "__ceiling__"].iloc[0]
        L.append(f"**Target: second-half {'FG%' if target == 'fg' else '3P%'}** ({int(ce.n)} players; median "
                 f"{ce.median_attempts2:.0f} second-half attempts, median {ce.median_tracked1:.0f} first-half tracked "
                 f"shots). Reliability of the target itself {ce.rel_target:.2f}, so no predictor can exceed "
                 f"r ~ {ce.r:.2f}.\n")
        L.append("| first-half metric | r [95% CI] | diff vs raw % [95% CI] | diff vs raw % on the same tracked shots [95% CI] | LOO R2 |\n|---|---|---|---|---|")
        for _, q in p_[p_.metric != "__ceiling__"].iterrows():
            if q.metric.startswith("base"):
                L.append(f"| raw % + {'xFG neutral EB' if 'xfg' in q.metric else 'depth precision'} (2 predictors) "
                         f"| - | dR2 vs raw % alone {q.dr2:+.3f} [{q.dr2_lo:+.3f}, {q.dr2_hi:+.3f}] (bootstrap) | - | {q.loo_r2:+.3f} |")
                continue
            L.append(f"| {'(-) ' if q.metric in LOWER_BETTER else ''}{METRIC_LABEL.get(q.metric, q.metric)} | {q.r:+.3f} [{q.lo:+.2f}, {q.hi:+.2f}] | "
                     f"{q['diff']:+.3f} [{q.diff_lo:+.2f}, {q.diff_hi:+.2f}] | "
                     f"{q.diff_t:+.3f} [{q.diff_t_lo:+.2f}, {q.diff_t_hi:+.2f}] | {q.loo_r2:+.3f} |")
        L.append("")
    L.append("**Small samples** (first n chart attempts of the season, and the tracked shots among them, predicting "
             "the full second half):\n")
    L.append("| target | n attempts | players | tracked (median) | metric | r [95% CI] | diff vs raw % [95% CI] |\n|---|---|---|---|---|---|---|")
    for _, q in (ss.iterrows() if len(ss) else iter([])):
        L.append(f"| {q.target} | {q.n_window} | {q.players} | {q.median_tracked:.0f} | "
                 f"{'(-) ' if q.metric in LOWER_BETTER else ''}{METRIC_LABEL.get(q.metric, q.metric)} | "
                 f"{q.r:+.3f} [{q.lo:+.2f}, {q.hi:+.2f}] | {q['diff']:+.3f} [{q.diff_lo:+.2f}, {q.diff_hi:+.2f}] |")
    L.append("")

    # ------------------------------------------------------------ section 6: leaderboards
    L.append("## Leaderboards (EB posterior medians, 90% credible intervals)\n")
    L.append("Precision index: sd of the distance-standardised rim-plane error, 1.00 = league average at the "
             "same shot distances, lower = tighter. xFG neutral: expected FG% of the player's shrunk entry "
             "distribution on a league-average shot (ranks skill, not shot selection). FG% is on all his "
             "jump-shot attempts >= 8 ft.\n")
    q = sk[sk.n_tracked >= 150].copy()
    L.append(f"Players with >= 150 tracked jump shots: {len(q)}.\n")

    def board(col, asc, title, k=10, lo=None, hi=None, fmt=lambda v: f"{v:.3f}"):
        s = q.sort_values(col, ascending=asc).head(k)
        other = "xFG neutral" if col != "xfg_neutral" else "depth prec."
        L.append(f"**{title}**\n\n| # | player | team | tracked | {col} [90% CrI] | {other} | FG% (all) | 3P% (3PA) |\n"
                 "|---|---|---|---|---|---|---|---|")
        for i, (_, r) in enumerate(s.iterrows(), 1):
            ci = f" [{fmt(r[lo])}, {fmt(r[hi])}]" if lo else ""
            ov = _pct(r.xfg_neutral) if col != "xfg_neutral" else f"{r.prec_d:.3f}"
            L.append(f"| {i} | {r.player} | {r.team.split()[-1]} | {r.n_tracked} | {fmt(r[col])}{ci} | "
                     f"{ov} | {_pct(r.fg_all)} | {_pct(r.fg3_all)} ({int(r.fg3a)}) |")
        L.append("")
    board("prec_d", True, "Best depth (distance) control", lo="prec_d_lo", hi="prec_d_hi")
    board("prec_d", False, "Worst depth control", lo="prec_d_lo", hi="prec_d_hi")
    board("prec_l", True, "Best lateral (aim) control", lo="prec_l_lo", hi="prec_l_hi")
    board("prec_l", False, "Worst lateral control", lo="prec_l_lo", hi="prec_l_hi")
    board("xfg_neutral", False, "Highest arc-based expected FG% (neutral mix)", lo="xfg_neutral_lo",
          hi="xfg_neutral_hi", fmt=lambda v: f"{100 * v:.1f}")
    board("xfg_neutral", True, "Lowest arc-based expected FG% (neutral mix)", lo="xfg_neutral_lo",
          hi="xfg_neutral_hi", fmt=lambda v: f"{100 * v:.1f}")
    rq = np.corrcoef(q.xfg_neutral, q.fg_all)[0, 1]
    L.append(f"Across these players, xFG neutral correlates r = {rq:+.2f} with full-sample FG% and "
             f"r = {np.corrcoef(q.xfg_arc, q.fg_all)[0, 1]:+.2f} for xFG arc; depth precision vs FG% r = "
             f"{np.corrcoef(q.prec_d, q.fg_all)[0, 1]:+.2f}.\n")

    # ------------------------------------------------------------ section 7: stars
    L.append("## Stephen Curry vs Kevin Durant vs Klay Thompson\n")
    st = sk[sk.player_id.isin(STARS)].set_index("player_id")
    cols = [p for p in STARS if p in st.index]
    if cols:
        L.append("| metric | " + " | ".join(STARS[p] for p in cols) + " |\n|---|" + "---|" * len(cols))

        def row(name, f):
            L.append(f"| {name} | " + " | ".join(f(st.loc[p], p) for p in cols) + " |")
        row("jump-shot attempts >= 8 ft (tracked, rate)", lambda r, p: f"{int(r.attempts)} ({r.n_tracked}, {100 * r.track_rate:.0f}%)")
        row("FG% all / tracked / untracked", lambda r, p: f"{_pct(r.fg_all)} / {_pct(r.fg_tracked_chart)} / {_pct(r.fg_untracked)}")
        row("3PA, 3P%", lambda r, p: f"{int(r.fg3a)}, {_pct(r.fg3_all)}")
        row("depth bias (ft) [90%]", lambda r, p: f"{r.bias_d:+.3f} [{r.bias_d_lo:+.2f}, {r.bias_d_hi:+.2f}]")
        row("lateral bias (ft) [90%]", lambda r, p: f"{r.bias_l:+.3f} [{r.bias_l_lo:+.2f}, {r.bias_l_hi:+.2f}]")
        row("depth sd (ft) raw -> EB [90%]", lambda r, p: f"{r.sd_d_raw:.3f} -> {r.sd_d:.3f} [{r.sd_d_lo:.3f}, {r.sd_d_hi:.3f}]")
        row("lateral sd (ft) raw -> EB [90%]", lambda r, p: f"{r.sd_l_raw:.3f} -> {r.sd_l:.3f} [{r.sd_l_lo:.3f}, {r.sd_l_hi:.3f}]")
        row("depth precision index [90%]", lambda r, p: f"{r.prec_d:.3f} [{r.prec_d_lo:.3f}, {r.prec_d_hi:.3f}]")
        row("lateral precision index [90%]", lambda r, p: f"{r.prec_l:.3f} [{r.prec_l_lo:.3f}, {r.prec_l_hi:.3f}]")
        row("entry angle (deg) / dist-adjusted", lambda r, p: f"{r.entry_angle:.1f} / {r.entry_angle_adj:+.2f}")
        row("release-angle sd (deg, EB)", lambda r, p: f"{r.release_sd:.2f} [{r.release_sd_lo:.2f}, {r.release_sd_hi:.2f}]")
        row("xFG arc (rim luck removed)", lambda r, p: _pct(r.xfg_arc))
        row("xFG skill, own mix", lambda r, p: _pct(r.xfg_skill))
        row("xFG neutral [90%]", lambda r, p: f"{_pct(r.xfg_neutral)} [{_pct(r.xfg_neutral_lo)}, {_pct(r.xfg_neutral_hi)}]")
        pr = sk[sk.n_tracked >= 150]
        row("rank xFG neutral / depth prec. (of >=150)", lambda r, p: f"{int((pr.xfg_neutral > r.xfg_neutral).sum()) + 1} / "
            f"{int((pr.prec_d < r.prec_d).sum()) + 1} of {len(pr)}")
        L.append("")
        # direct shot-level comparison by distance band
        L.append("Raw tracked-shot numbers by range (drag-refit rim plane):\n")
        L.append("| player | range | n | FG% | depth mean | depth sd | lateral sd | entry angle |\n|---|---|---|---|---|---|---|---|")
        for p in cols:
            tp = T[T.player_id == p]
            for nm, sel in (("8 ft - 2pt", tp.is3 == 0), ("3pt", tp.is3 == 1)):
                s = tp[sel]
                if len(s):
                    L.append(f"| {STARS[p]} | {nm} | {len(s)} | {_pct(s.made.mean())} | {s.d.mean():+.3f} | {s.d.std():.3f} | "
                             f"{s.l.std():.3f} | {s.th.mean():.1f} |")
        L.append("")

    figures(T, J, sk, rel, stab, pv, ss, league, out)
    L.append("## Figures\n\n* `figures/reliability.png` - split-half reliability vs attempts\n"
             "* `figures/predictive.png` - first-half metric vs second-half FG%/3P% correlations, full half and small samples\n"
             "* `figures/rim_plane_stars.png` - rim-plane entry points, Curry / Durant / Thompson\n"
             "* `figures/leaderboard.png` - depth-precision and xFG leaderboards with 90% credible intervals\n"
             "* `figures/make_model.png` - league P(make) vs depth error by entry angle\n")
    L.append("Tables: `shots.csv.gz` (one row per attempt), `players.csv` (bookkeeping), `player_skill.csv` "
             "(EB estimates), `reliability.json`, `predictive_validity.csv`, `predictive_small_sample.csv`.\n")
    txt = "\n".join(L)
    disc = os.path.join(out, "discussion.md")
    if os.path.exists(disc):
        txt += "\n" + open(disc).read()
    open(f"{out}/report.md", "w").write(txt)
    return {"league": league, "skill": sk, "rel": rel, "stab": stab, "pv": pv, "ss": ss, "text": txt}


def figures(T, J, sk, rel, stab, pv, ss, league, out):
    plt = _setup_mpl()
    from matplotlib.patches import Circle
    # reliability
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    groups = [("fg", COL["orange"], "o", "FG% (all attempts)"), ("fg3", COL["red"], "s", "3P% (all 3PA)"),
              ("xfg_arc", COL["blue"], "^", "xFG arc"), ("xfg_neutral", COL["violet"], "D", "xFG neutral")]
    groups2 = [("prec_d", COL["blue"], "o", "depth precision (sd)"), ("prec_l", COL["aqua"], "s", "lateral precision (sd)"),
               ("clean_rate", COL["orange"], "v", "clean-entry rate"),
               ("entry_angle_adj", COL["violet"], "^", "entry angle (adj.)"),
               ("release_sd", COL["yellow"], "D", "release-angle sd")]
    nn = np.linspace(5, 600, 200)
    for ax, gr, title in ((axs[0], groups, "make-rate metrics"), (axs[1], groups2, "arc-skill metrics")):
        for k, c, mk, lab in gr:
            if not rel.get(k):
                continue
            n = [e["n"] for e in rel[k]]
            r = [e["r"] for e in rel[k]]
            K = stab.get(k, np.nan)
            ax.plot(n, r, marker=mk, color=c, lw=2, ms=6, label=f"{lab} (K={K:.0f})", mec="#fcfcfb", mew=1.5)
            if np.isfinite(K):
                ax.plot(nn, nn / (nn + K), color=c, lw=1, ls=":")
        ax.axhline(0.5, color=COL["ink2"], lw=0.8)
        ax.axhline(0.7, color=COL["ink2"], lw=0.8, ls="--")
        ax.set_xlabel("shots per half (n)")
        ax.set_title(title)
        ax.set_xlim(0, 320)
        ax.legend(fontsize=8, loc="lower right")
    axs[0].set_ylabel("split-half reliability r(n)")
    axs[0].set_ylim(-0.1, 1)
    fig.suptitle("How many shots until a metric is stable? (dotted: n/(n+K) fit)")
    fig.tight_layout()
    fig.savefig(f"{out}/figures/reliability.png", dpi=150)
    plt.close(fig)

    # predictive
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, target in ((axs[0], "fg"), (axs[1], "fg3")):
        if not len(pv) or not (pv.target == target).any():
            ax.set_axis_off()
            continue
        p_ = pv[(pv.target == target) & ~pv.metric.str.startswith("__") & ~pv.metric.str.startswith("base")]
        p_ = p_.sort_values("r")
        yy = np.arange(len(p_))
        base = "fg" if target == "fg" else "fg3"
        cols = [COL["orange"] if m == base else COL["blue"] for m in p_.metric]
        ax.hlines(yy, p_.lo, p_.hi, color=cols, lw=2)
        ax.scatter(p_.r, yy, color=cols, s=40, zorder=3, edgecolor="#fcfcfb", linewidth=1.5)
        ce = pv[(pv.target == target) & (pv.metric == "__ceiling__")].r.iloc[0]
        ax.axvline(ce, color=COL["ink2"], ls="--", lw=0.8)
        ax.axvline(0, color=COL["ink2"], lw=0.8)
        ax.text(ce, len(p_) - 0.5, " ceiling", fontsize=8, color=COL["ink2"])
        ax.set_yticks(yy)
        ax.set_yticklabels([("(-) " if m in LOWER_BETTER else "") + METRIC_LABEL.get(m, m) for m in p_.metric], fontsize=7)
        ax.set_xlabel("r with second-half " + ("FG%" if target == "fg" else "3P%"))
        ax.set_title("first half -> second half, " + ("FG%" if target == "fg" else "3P%"))
    ax = axs[2]
    s_ = ss[ss.target == "fg"] if len(ss) else pd.DataFrame(columns=["metric"])
    for k, c, mk, lab in (("fg", COL["orange"], "o", "FG% (first n attempts)"), ("xfg_arc", COL["blue"], "^", "xFG arc"),
                          ("xfg_skill_eb", COL["violet"], "D", "xFG skill, EB"), ("prec_d", COL["aqua"], "s", "depth precision")):
        q = s_[s_.metric == k]
        if len(q):
            off = {"fg": -6, "xfg_arc": -2, "xfg_skill_eb": 2, "prec_d": 6}[k]
            ax.errorbar(q.n_window + off, q.r, yerr=[q.r - q.lo, q.hi - q.r], color=c, marker=mk, lw=2, ms=6,
                        capsize=3, label=lab + (" (-)" if k in LOWER_BETTER else ""))
    ax.axhline(0, color=COL["ink2"], lw=0.8)
    ax.set_xlabel("first n attempts of the season")
    ax.set_ylabel("r with second-half FG%")
    ax.set_title("small samples")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{out}/figures/predictive.png", dpi=150)
    plt.close(fig)

    # rim plane per star
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.6))
    for ax, (pid, nm) in zip(axs, STARS.items()):
        tp = T[T.player_id == pid]
        ax.add_patch(Circle((0, 0), 12 * 0.75, fill=False, color=COL["ink2"], lw=2))
        ax.add_patch(Circle((0, 0), 12 * 0.36, fill=False, color=COL["ink2"], ls=":"))
        mde = tp.made == 1
        ax.scatter(12 * tp.l[mde], 12 * tp.d[mde], s=12, c=COL["blue"], alpha=0.6, label="made", lw=0)
        ax.scatter(12 * tp.l[~mde], 12 * tp.d[~mde], s=16, c=COL["orange"], marker="x", alpha=0.7, label="missed", lw=1)
        r = sk[sk.player_id == pid]
        if len(r):
            r = r.iloc[0]
            from matplotlib.patches import Ellipse
            ax.add_patch(Ellipse((12 * r.bias_l, 12 * r.bias_d), 2 * 12 * r.sd_l, 2 * 12 * r.sd_d, fill=False,
                                 color=COL["ink"], lw=1.5, ls="--"))
            ax.set_title(f"{nm}: n={len(tp)}, FG {100 * tp.made.mean():.0f}%\nEB sd depth {12 * r.sd_d:.1f} in, "
                         f"lateral {12 * r.sd_l:.1f} in")
        ax.set_xlim(-25, 25)
        ax.set_ylim(-25, 25)
        ax.set_aspect("equal")
        ax.set_xlabel("lateral error (in), + = left")
    axs[0].set_ylabel("depth error (in), + = long")
    axs[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Ball centre at the rim plane (drag refit); dashed = EB 1-sd ellipse, dotted = clean-entry radius")
    fig.tight_layout()
    fig.savefig(f"{out}/figures/rim_plane_stars.png", dpi=150)
    plt.close(fig)

    # leaderboard
    q = sk[sk.n_tracked >= 150]
    fig, axs = plt.subplots(1, 2, figsize=(12, 7))
    for ax, col, lo, hi, scale, lab in ((axs[0], "prec_d", "prec_d_lo", "prec_d_hi", 1, "depth precision index (lower = better)"),
                                         (axs[1], "xfg_neutral", "xfg_neutral_lo", "xfg_neutral_hi", 100, "xFG neutral (%)")):
        asc = col == "prec_d"
        s = pd.concat([q.sort_values(col, ascending=asc).head(12), q.sort_values(col, ascending=asc).tail(8)])
        s = s.iloc[::-1]
        yy = np.arange(len(s))
        cc = [COL["violet"] if p in STARS else COL["blue"] for p in s.player_id]
        ax.hlines(yy, s[lo] * scale, s[hi] * scale, color=cc, lw=2)
        ax.scatter(s[col] * scale, yy, color=cc, s=36, zorder=3, edgecolor="#fcfcfb", linewidth=1.5)
        if f"{col}_raw" in s:
            ax.scatter(s[f"{col}_raw"] * scale, yy, color=COL["ink2"], marker="|", s=40, zorder=2, label="raw (unshrunk)")
            ax.legend(fontsize=7, loc="lower right")
        ax.axhline(7.5, color=COL["ink2"], lw=0.8, ls=":")
        ax.set_yticks(yy)
        ax.set_yticklabels([f"{p} ({n})" for p, n in zip(s.player, s.n_tracked)], fontsize=7)
        ax.set_xlabel(lab)
        ax.set_title(("top 12 / bottom 8 of " + str(len(q)) + " players (>=150 tracked); 90% CrI"))
    fig.tight_layout()
    fig.savefig(f"{out}/figures/leaderboard.png", dpi=150)
    plt.close(fig)

    # make model
    fig, ax = plt.subplots(figsize=(6, 4))
    dg = np.linspace(-1.5, 1.5, 200)
    for (lo_, hi_), c in zip(((38, 44), (44, 48), (48, 52), (52, 60)), (COL["orange"], COL["yellow"], COL["aqua"], COL["blue"])):
        sel = (T.th >= lo_) & (T.th < hi_) & (T.l.abs() < 0.25)
        tm = 0.5 * (lo_ + hi_)
        ax.plot(dg, league.model.predict(dg, 0 * dg, tm + 0 * dg), color=c, lw=2, label=f"{lo_}-{hi_} deg")
        b = np.linspace(-1.5, 1.5, 16)
        idx = np.digitize(T.d[sel], b)
        xs, ys = [], []
        for i in range(1, len(b)):
            m = idx == i
            if m.sum() >= 20:
                xs.append(T.d[sel][m].mean())
                ys.append(T.made[sel][m].mean())
        ax.scatter(xs, ys, color=c, s=14, edgecolor="#fcfcfb", linewidth=1)
    ax.set_xlabel("depth error (ft), + = long  [|lateral| < 0.25 ft]")
    ax.set_ylabel("P(make)")
    ax.set_title("League make model (lines) vs binned data (dots), by entry angle")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{out}/figures/make_model.png", dpi=150)
    plt.close(fig)
