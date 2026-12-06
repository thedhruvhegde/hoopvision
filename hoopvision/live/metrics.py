r"""Evaluation of a live predictor: horizon metrics, decision times, information.

Horizon slicing.  For a shot with reference rim-crossing time t_rim and
streaming outputs p(t_k), the prediction "h seconds before the rim" is the
output of the LAST update with t_k <= t_rim - h (causal).  Because frames are
discrete, the effective horizon h_eff = t_rim - t_k lies in [h, h + dt).
Shots without any initialised update by then fall back to a supplied prior
probability (the location-only baseline), so every horizon is evaluated on the
same set of shots.

Metrics.  AUC (Mann-Whitney), Brier score, log loss, ECE with 10 equal-width
bins, all from learning/metrics.py; percentile CIs from a cluster bootstrap
that resamples whole groups (games / sessions).

Decision time.  For thresholds (lo, hi), a shot is *locked* at the earliest
update k* such that p_j >= hi for all j >= k* (a "make" call) or p_j <= lo for
all j >= k* (a "miss" call), over updates up to t_rim.  The lead time is
t_rim - t_{k*}.  "Locked" uses the future to certify that the call never
reverses (an offline definition).  Two causal (deployable) rules are also
reported: the *first crossing* (earliest k with p_k >= hi or p_k <= lo) and the
*persistent* crossing (earliest k at which p has stayed beyond the threshold
for the last 0.1 s).

Information.  For any predictor q, the expected cross-entropy upper-bounds the
conditional entropy, E[-log q(Y|Z)] >= H(Y|Z), so
        I(Y; Z_h) = H(Y) - H(Y|Z_h) >= H(Y) - CE_h ,
where Z_h is everything observed up to horizon h and CE_h the held-out log
loss of the calibrated predictor.  H(Y) is estimated by the held-out log loss
of the base-rate predictor.  The lower bound in bits, and its increase per
0.1 s of flight, measure how fast the stream resolves the outcome.
"""
from __future__ import annotations

import numpy as np

from ..learning.metrics import bootstrap_ci, brier, log_loss, murphy_decomposition, roc_auc

LN2 = np.log(2)


def ece(y, p, n_bins: int = 10) -> float:
    return murphy_decomposition(y, p, n_bins)["ece"]


METRICS = {"auc": roc_auc, "brier": brier, "log_loss": log_loss, "ece": ece,
           "accuracy": lambda y, p: float(np.mean((np.asarray(p) >= 0.5) == np.asarray(y).astype(bool)))}


def slice_at(times_list, values_list, cutoffs, fallback):
    """Value of the last update with t <= cutoff per shot (fallback if none).

    Returns (values, used_time or nan)."""
    v = np.empty(len(cutoffs))
    tu = np.full(len(cutoffs), np.nan)
    for i, (ts, vs, c) in enumerate(zip(times_list, values_list, cutoffs)):
        j = np.searchsorted(ts, c + 1e-9) - 1
        if j >= 0 and np.isfinite(vs[j]):
            v[i], tu[i] = vs[j], ts[j]
        else:
            v[i] = fallback[i]
    return v, tu


def metric_table(y, p, groups, n_boot=1000, rng=None, names=("auc", "brier", "log_loss", "ece", "accuracy")):
    out = {}
    for n in names:
        f = METRICS[n]
        val = f(y, p)
        lo, hi = bootstrap_ci(f, y, p, n_boot=n_boot, groups=groups, rng=rng)
        out[n] = (float(val), lo, hi)
    return out


def info_lower_bound_bits(y, p, p_base) -> float:
    return (log_loss(y, p_base) - log_loss(y, p)) / LN2


def _persist_call(ts, above, below, window):
    """Earliest k such that every update in (t_k - window, t_k] is beyond the threshold
    (and the window holds at least two updates)."""
    for k in range(len(ts)):
        j = np.searchsorted(ts, ts[k] - window, side="right")
        if k - j + 1 < 2 or ts[k] - ts[j] < 0.5 * window:
            continue
        if above[j:k + 1].all():
            return k, 1
        if below[j:k + 1].all():
            return k, 0
    return None, -1


def decision_times(times_list, p_list, t_rim, y, lo=0.1, hi=0.9, persist=0.1):
    """Per shot: lead times and calls of three rules (locked / first crossing / persistent).

    Calls: 1 = make, 0 = miss, -1 = no call.  Lead times in s (nan if no call).
    The persistent rule is causal: it calls at the first update at which P has stayed
    beyond the threshold for the last ``persist`` seconds (a hysteresis that trades a
    little lead time for robustness to single-frame noise)."""
    res = []
    pers = []
    for ts, ps, tr in zip(times_list, p_list, t_rim):
        m = np.isfinite(ps) & (ts <= tr + 1e-9)
        ts_, ps_ = ts[m], ps[m]
        lock_t, lock_c, first_t, first_c = np.nan, -1, np.nan, -1
        if len(ps_):
            above, below = ps_ >= hi, ps_ <= lo
            # suffix-all via reversed cumulative AND
            suf_a = np.flip(np.logical_and.accumulate(np.flip(above)))
            suf_b = np.flip(np.logical_and.accumulate(np.flip(below)))
            if suf_a.any():
                k = int(np.argmax(suf_a)); lock_t, lock_c = tr - ts_[k], 1
            elif suf_b.any():
                k = int(np.argmax(suf_b)); lock_t, lock_c = tr - ts_[k], 0
            fc = np.flatnonzero(above | below)
            if len(fc):
                k = fc[0]; first_t, first_c = tr - ts_[k], int(above[k])
            kp, cp = _persist_call(ts_, above, below, persist)
            pers.append((tr - ts_[kp] if kp is not None else np.nan, cp))
        else:
            pers.append((np.nan, -1))
        res.append((lock_t, lock_c, first_t, first_c))
    r = np.array(res, float)
    pr = np.array(pers, float)
    return {"lock_lead": r[:, 0], "lock_call": r[:, 1].astype(int), "first_lead": r[:, 2],
            "first_call": r[:, 3].astype(int), "persist_lead": pr[:, 0], "persist_call": pr[:, 1].astype(int),
            "y": np.asarray(y, int)}


def decision_summary(d) -> dict:
    out = {}
    for kind in ("lock", "first", "persist"):
        c, lead, y = d[f"{kind}_call"], d[f"{kind}_lead"], d["y"]
        called = c >= 0
        out[kind] = {"frac_called": float(called.mean()),
                     "accuracy": float(np.mean(c[called] == y[called])) if called.any() else np.nan,
                     "lead_median": float(np.median(lead[called])) if called.any() else np.nan,
                     "lead_q25": float(np.quantile(lead[called], 0.25)) if called.any() else np.nan,
                     "lead_q75": float(np.quantile(lead[called], 0.75)) if called.any() else np.nan,
                     "frac_make_calls": float(np.mean(c[called] == 1)) if called.any() else np.nan,
                     "n_called": int(called.sum())}
    return out


def calls_at_lead(d, kind, lead_min):
    """Fraction of shots called at least lead_min before the rim, and their accuracy."""
    c, lead, y = d[f"{kind}_call"], d[f"{kind}_lead"], d["y"]
    sel = (c >= 0) & (lead >= lead_min)
    return float(sel.mean()), (float(np.mean(c[sel] == y[sel])) if sel.any() else np.nan)
