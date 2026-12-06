r"""Probabilistic classification metrics and statistical comparison of models.

AUC as a U-statistic.  The ROC AUC equals the probability that a random
positive scores higher than a random negative (ties count 1/2):

    AUC = 1/(m n) sum_i sum_j psi(X_i, Y_j),  psi(x, y) = 1[x > y] + 1/2 1[x = y],

computed in O(N log N) via mid-ranks (Mann-Whitney):
    AUC = (R_+ - m (m + 1)/2) / (m n),  R_+ = sum of ranks of the positives.

DeLong, DeLong & Clarke-Pearson (1988) variance of correlated AUCs.  Structural
components  V10_i = mean_j psi(X_i, Y_j),  V01_j = mean_i psi(X_i, Y_j);
for two models evaluated on the SAME shots,

    S10 = cov(V10 over positives), S01 = cov(V01 over negatives),
    Var(AUC_a - AUC_b) = c^T (S10/m + S01/n) c,  c = (1, -1),

and z = (AUC_a - AUC_b) / sqrt(Var) is ~N(0, 1) under H0.  This is the test of
"location + trajectory" vs "location only" per player.  Fast mid-rank version
of Sun & Xu (2014).

Brier score and Murphy's (1973) decomposition over K probability bins:
    BS = (1/N) sum (p_i - y_i)^2
       = REL - RES + UNC   (+ within-bin variance term),
    REL = (1/N) sum_k n_k (pbar_k - ybar_k)^2   (calibration; lower is better)
    RES = (1/N) sum_k n_k (ybar_k - ybar)^2     (sharpness;   higher is better)
    UNC = ybar (1 - ybar).
Expected calibration error ECE = sum_k (n_k / N) |pbar_k - ybar_k|.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def midrank(x: np.ndarray) -> np.ndarray:
    return stats.rankdata(x, method="average")


def roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y).astype(bool)
    m, n = y.sum(), (~y).sum()
    if m == 0 or n == 0:
        return float("nan")
    r = midrank(s)
    return float((r[y].sum() - m * (m + 1) / 2) / (m * n))


def roc_curve(y, s):
    order = np.argsort(-np.asarray(s))
    y = np.asarray(y)[order].astype(bool)
    tps, fps = np.cumsum(y), np.cumsum(~y)
    return np.r_[0, fps / max(fps[-1], 1)], np.r_[0, tps / max(tps[-1], 1)]


def delong_components(y, scores: np.ndarray):
    """scores: (k, N) for k models. Returns AUCs (k,), V10 (k, m), V01 (k, n)."""
    y = np.asarray(y).astype(bool)
    pos, neg = scores[:, y], scores[:, ~y]
    m, n = pos.shape[1], neg.shape[1]
    aucs, V10, V01 = [], [], []
    for k in range(scores.shape[0]):
        tx = midrank(pos[k])
        ty = midrank(neg[k])
        tz = midrank(np.concatenate([pos[k], neg[k]]))
        auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
        V10.append((tz[:m] - tx) / n)
        V01.append(1 - (tz[m:] - ty) / m)
        aucs.append(auc)
    return np.array(aucs), np.array(V10), np.array(V01)


def delong_test(y, s_a, s_b) -> dict:
    aucs, V10, V01 = delong_components(y, np.vstack([s_a, s_b]))
    m, n = V10.shape[1], V01.shape[1]
    S = np.cov(V10) / m + np.cov(V01) / n
    c = np.array([1.0, -1.0])
    var = float(c @ S @ c)
    z = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else 0.0
    return {"auc_a": aucs[0], "auc_b": aucs[1], "diff": aucs[0] - aucs[1], "se": np.sqrt(max(var, 0)),
            "z": z, "p": float(2 * stats.norm.sf(abs(z))),
            "ci_a": aucs[0] + np.array([-1.96, 1.96]) * np.sqrt(S[0, 0]),
            "ci_b": aucs[1] + np.array([-1.96, 1.96]) * np.sqrt(S[1, 1])}


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def brier_skill(y, p) -> float:
    """1 - BS / BS_climatology; > 0 means better than always predicting the base rate."""
    yb = np.mean(y)
    return 1 - brier(y, p) / max(yb * (1 - yb), 1e-12)


def murphy_decomposition(y, p, n_bins: int = 10) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    bins = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    N, yb = len(y), y.mean()
    rel = res = 0.0
    ece = 0.0
    table = []
    for k in range(n_bins):
        sel = bins == k
        nk = sel.sum()
        if nk == 0:
            continue
        pk, ok = p[sel].mean(), y[sel].mean()
        rel += nk * (pk - ok) ** 2
        res += nk * (ok - yb) ** 2
        ece += nk / N * abs(pk - ok)
        table.append((k, nk, pk, ok))
    unc = yb * (1 - yb)
    # BS = REL - RES + UNC holds exactly only if forecasts are constant within bins;
    # the 'remainder' reports the within-bin contribution.
    bs = brier(y, p)
    rel, res = rel / N, res / N
    return {"brier": bs, "reliability": rel, "resolution": res, "uncertainty": unc,
            "remainder": bs - (rel - res + unc), "ece": ece, "table": table}


def log_loss(y, p, eps=1e-15) -> float:
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def accuracy(y, p, thr=0.5) -> float:
    return float(np.mean((np.asarray(p) >= thr) == np.asarray(y).astype(bool)))


def bootstrap_ci(stat, *arrays, n_boot: int = 2000, alpha: float = 0.05, groups=None, rng=None):
    """Percentile bootstrap; if `groups` is given resample whole groups (sessions)
    so that within-session correlation is respected (cluster bootstrap)."""
    rng = np.random.default_rng(0) if rng is None else rng
    arrays = [np.asarray(a) for a in arrays]
    N = len(arrays[0])
    vals = []
    if groups is None:
        for _ in range(n_boot):
            idx = rng.integers(0, N, N)
            vals.append(stat(*[a[idx] for a in arrays]))
    else:
        g = np.asarray(groups)
        ug = np.unique(g)
        members = {u: np.flatnonzero(g == u) for u in ug}
        for _ in range(n_boot):
            pick = rng.choice(ug, len(ug))
            idx = np.concatenate([members[u] for u in pick])
            vals.append(stat(*[a[idx] for a in arrays]))
    vals = np.asarray(vals, float)
    vals = vals[np.isfinite(vals)]
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def summarize(y, p) -> dict:
    return {"n": int(len(y)), "base_rate": float(np.mean(y)), "accuracy": accuracy(y, p),
            "auc": roc_auc(y, p), "brier": brier(y, p), "brier_skill": brier_skill(y, p),
            "log_loss": log_loss(y, p), "ece": murphy_decomposition(y, p)["ece"]}
