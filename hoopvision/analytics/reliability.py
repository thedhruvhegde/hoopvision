r"""How many attempts until a shooting metric is reliable, and which metric predicts the future?

Split-half reliability.  For an attempt budget n, take every player with >= 2n shots in the
metric's pool, draw 2n of his shots at random without replacement, split them into two
disjoint halves of n, compute the metric on each half, and correlate the halves across
players (Pearson r).  Averaging over many random draws gives r(n), the reliability of the
metric measured on n shots: the share of between-player variance that is true signal,
    r(n) = var(true) / (var(true) + var(noise)/n) = n / (n + K) ,   K = var(noise) / var(true).
K is the *stabilisation point* (r = 0.5); it is fitted by least squares on the r(n) curve.
The Spearman-Brown prophecy formula  r(kn) = k r(n) / (1 + (k - 1) r(n))  follows from the same
model and extrapolates r beyond the largest testable n.

Only players with >= 2n shots enter level n, so high levels are measured on high-volume
players (a narrower, more homogeneous group, which LOWERS r for skills whose spread is
driven by role).  We therefore also report r(n) on a fixed panel of players (all levels on the
same players with >= 2 n_max shots), where the n/(n+K) model is directly testable.

Predictive validity.  Each player's games are ordered by date and split at the middle game;
metrics measured in the first half predict FG% / 3P% on ALL of his second-half attempts
(tracked or not).  We report the Pearson correlation with a percentile bootstrap CI over
players, paired bootstrap CIs for the difference against first-half FG%, and leave-one-out
out-of-sample R^2 of a linear prediction  y2 = a + b x1 .  The small-sample version truncates the
first half to the player's first n chart attempts (and the tracked shots among them), which is
the question a front office actually faces: n attempts in, which number should I trust?
"""
from __future__ import annotations

import numpy as np

from .skill import League, raw_player_metrics


def _ranks_within(pid, rng):
    """Random rank of each shot within its player (0..n_j-1)."""
    key = rng.random(len(pid))
    o = np.lexsort((key, pid))
    rank = np.empty(len(pid), int)
    sp = pid[o]
    start = np.r_[0, np.flatnonzero(np.diff(sp)) + 1]
    cnt = np.diff(np.r_[start, len(sp)])
    rank[o] = np.arange(len(sp)) - np.repeat(start, cnt)
    return rank


def _pearson(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return np.nan
    a, b = a[ok], b[ok]
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / den) if den > 0 else np.nan


def split_half_curve(pid, metric_fn, levels, n_split=200, seed=0, min_players=15, panel_n=None):
    """r(n) for each n in levels.

    metric_fn(w) -> dict name -> per-player array (codes 0..G-1), computed on the shots with
    weight w = 1 (0/1 float array).  Each random split evaluates every metric on the same halves.
    panel_n: if set, only players with >= 2 * panel_n shots are used at every level.
    Returns {name: [ {n, players, r, r_lo, r_hi}, ... ]}."""
    rng = np.random.default_rng(seed)
    counts = np.bincount(pid)
    out: dict[str, list] = {}
    for n in levels:
        if panel_n is not None and n > panel_n:
            continue
        need = 2 * (panel_n if panel_n else n)
        elig = counts >= need
        if elig.sum() < min_players:
            continue
        rs: dict[str, list] = {}
        e = elig[pid]
        for _ in range(n_split):
            rank = _ranks_within(pid, rng)
            A = metric_fn((e & (rank < n)).astype(float))
            B = metric_fn((e & (rank >= n) & (rank < 2 * n)).astype(float))
            for k in A:
                rs.setdefault(k, []).append(_pearson(A[k][elig], B[k][elig]))
        for k, v in rs.items():
            v = np.asarray(v, float)
            v = v[np.isfinite(v)]
            if len(v) == 0:
                continue
            rbar = float(np.tanh(np.mean(np.arctanh(np.clip(v, -0.999, 0.999)))))
            out.setdefault(k, []).append({"n": int(n), "players": int(elig.sum()), "r": rbar,
                                          "r_lo": float(np.quantile(v, 0.05)), "r_hi": float(np.quantile(v, 0.95))})
    return out


def fit_stabilization(curve):
    """Least-squares K in r(n) = n / (n + K) (r clipped to (0, 1)); returns K and n for r=0.7."""
    from scipy.optimize import minimize_scalar
    n = np.array([c["n"] for c in curve], float)
    r = np.array([c["r"] for c in curve], float)
    if len(n) == 0:
        return np.nan, np.nan
    f = lambda lk: np.sum((r - n / (n + np.exp(lk))) ** 2)  # noqa: E731
    res = minimize_scalar(f, bounds=(np.log(1.0), np.log(1e5)), method="bounded")
    K = float(np.exp(res.x))
    return K, 7 / 3 * K


def spearman_brown(r, k):
    return k * r / (1 + (k - 1) * r)


# ------------------------------------------------------------------ predictive validity
def bootstrap_corr(x, y, n_boot=1000, seed=0, base=None):
    """Pearson r with percentile CI; if base is given also the paired difference r(x) - r(base)."""
    rng = np.random.default_rng(seed)
    ok = np.isfinite(x) & np.isfinite(y) & (np.isfinite(base) if base is not None else True)
    x, y = x[ok], y[ok]
    b = base[ok] if base is not None else None
    r = _pearson(x, y)
    bs, ds = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(x), len(x))
        bs.append(_pearson(x[i], y[i]))
        if b is not None:
            ds.append(bs[-1] - _pearson(b[i], y[i]))
    out = {"r": r, "lo": float(np.nanquantile(bs, 0.025)), "hi": float(np.nanquantile(bs, 0.975)), "n": int(len(x))}
    if b is not None:
        out["diff"] = r - _pearson(b, y)
        out["diff_lo"], out["diff_hi"] = float(np.nanquantile(ds, 0.025)), float(np.nanquantile(ds, 0.975))
        out["p_better"] = float(np.mean(np.asarray(ds) > 0))
    return out


def loo_r2(X, y, w=None):
    """Leave-one-out out-of-sample R^2 of weighted least squares y ~ 1 + X (vs the LOO mean)."""
    X = np.column_stack([np.ones(len(y)), np.atleast_2d(np.asarray(X, float).T).T])
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    WX = X * w[:, None]
    H = X @ np.linalg.solve(X.T @ WX, WX.T)  # hat matrix of WLS
    beta = np.linalg.solve(X.T @ WX, WX.T @ y)
    res = y - X @ beta
    loo = res / (1 - np.diag(H))
    # baseline: weighted LOO mean
    sw, swy = w.sum(), (w * y).sum()
    mu_loo = (swy - w * y) / (sw - w)
    sse = np.sum(w * loo ** 2)
    sst = np.sum(w * (y - mu_loo) ** 2)
    return float(1 - sse / sst)


def half_split_by_date(df):
    """Per player: 1 for shots in the first half of his games (by date), 2 for the second."""
    import pandas as pd
    g = df[["player_id", "game_id", "date"]].drop_duplicates(["player_id", "game_id"])
    g = g.sort_values(["player_id", "date", "game_id"])
    g["k"] = g.groupby("player_id").cumcount()
    g["G"] = g.groupby("player_id")["game_id"].transform("size")
    g["half"] = np.where(g["k"] < g["G"] / 2, 1, 2)
    m = df.merge(g[["player_id", "game_id", "half"]], on=["player_id", "game_id"], how="left")
    return pd.Series(m["half"].to_numpy(), index=df.index)


def first_n_attempts(df, n):
    """Mask of each player's first n chart attempts in date / event order."""
    o = df.sort_values(["player_id", "date", "game_id", "event_id"])
    k = o.groupby("player_id").cumcount()
    m = (k < n).reindex(df.index)
    return m.to_numpy()


def metrics_from_window(league: League, tracked, attempts, pids):
    """Per-player metrics (arrays aligned to `pids`) from a window of attempts and its tracked subset."""
    codes = {p: i for i, p in enumerate(pids)}
    G = len(pids)
    out = {}
    ap = attempts["player_id"].map(codes).to_numpy()
    okA = ~np.isnan(ap.astype(float))
    ap = ap[okA].astype(int)
    made = attempts["made"].to_numpy()[okA].astype(float)
    nA = np.bincount(ap, minlength=G)
    out["n_attempts"] = nA
    with np.errstate(invalid="ignore", divide="ignore"):
        out["fg"] = np.bincount(ap, made, G) / nA
        is3 = attempts["is3"].to_numpy()[okA] == 1
        n3 = np.bincount(ap[is3], minlength=G)
        out["fg3"] = np.bincount(ap[is3], made[is3], G) / n3
        out["n3"] = n3
    tp = tracked["player_id"].map(codes).to_numpy()
    okT = ~np.isnan(tp.astype(float))
    t = tracked[okT]
    tp = tp[okT].astype(int)
    z = league.shot_z(t)
    sh = {"d": t["d"].to_numpy(), "l": t["l"].to_numpy(), "th": t["th"].to_numpy(),
          "made": t["made"].to_numpy(), **z}
    raw = raw_player_metrics(league, tp, sh, G=G)
    raw["fg_tracked"] = raw.pop("fg")
    raw["n_tracked"] = raw.pop("n")
    out.update(raw)
    return out
