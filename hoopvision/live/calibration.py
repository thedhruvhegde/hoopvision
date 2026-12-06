r"""Time-to-rim dependent calibration of the live P(make).

Base feature vector at an update (all causal: computed from the filter state):

    phi = ( logit P_phys , logit P_committed ,  |d| ,  d ,  |l| ,  alpha [deg] ,  log sd_e ,  tau )

with P_phys the effective-hoop (clean entry) Gaussian probability and P_committed
the Gaussian probability that the centre crosses within R - r_b/2 (rim-ins
included), both clipped to [1e-3, 1-1e-3],
d / l the predicted depth / lateral entry offsets [m], alpha the predicted
entry angle, sd_e = sqrt(S_xx + S_yy) the predicted 1-sigma entry-point
uncertainty [m], and tau the predicted time-to-rim [s].

Calibration map.  A logistic model whose coefficients vary linearly with the
predicted time-to-rim (a varying-coefficient model):

    logit P(make | phi) = b_0 + b_tau tau + sum_j (beta_j + gamma_j tau) phi_j ,

i.e. ordinary L2-regularised logistic regression (Newton/IRLS,
learning/logistic.py) on the design [phi, tau * phi].  Early in flight the
geometric features are noisy and their weights should shrink; the gamma_j
terms let the model learn this from data, while the logit-P_phys term lets
the map collapse to a temperature-scaled physics probability when that is
optimal.  Rows are all updates of the training shots (each shot contributes a
trajectory of correlated rows), so cross-validation must hold out whole
*groups* (games for SportVU, sessions for phone video) -- see
``grouped_oof_predictions``.

When the arc does not reach the rim plane (apex below the rim) the geometric
features are undefined; they are imputed with "far short" values and P_phys = 1e-3.
"""
from __future__ import annotations

import numpy as np

from ..learning.logistic import LogisticRegression
from ..learning.metrics import log_loss

FEATURE_NAMES = ["logit_p_phys", "logit_p_committed", "abs_depth", "depth", "abs_lateral", "entry_angle_deg", "log_entry_sd", "ttr"]
N_BASE = len(FEATURE_NAMES)


def _logit(p):
    p = float(np.clip(p if np.isfinite(p) else 1e-3, 1e-3, 1 - 1e-3))
    return np.log(p / (1 - p))


def base_features(p_phys, rim, p_committed=np.nan) -> np.ndarray:
    lp, lc = _logit(p_phys), _logit(p_committed)
    if rim is None or not rim.reaches:
        return np.array([lp, lc, 0.5, -0.5, 0.0, 35.0, np.log(0.3), 0.0])
    sd = max(rim.entry_sd, 1e-4) if np.isfinite(rim.entry_sd) else 0.3
    return np.array([lp, lc, abs(rim.depth), rim.depth, abs(rim.lateral), np.degrees(rim.angle), np.log(sd),
                     float(np.clip(rim.ttr, 0, 1.5))])


def design(F: np.ndarray) -> np.ndarray:
    F = np.atleast_2d(F)
    tau = F[:, -1:]
    return np.hstack([F, tau * F[:, :-1]])


class TimeCalibrator:
    def __init__(self, lam: float = 1.0):
        self.lam = lam

    def fit(self, F, y):
        self.model = LogisticRegression(lam=self.lam).fit(design(F), y)
        return self

    def predict(self, F) -> np.ndarray:
        return self.model.predict_proba(design(F))

    def predict_one(self, f) -> float:
        return float(self.predict(f[None])[0])


def select_lambda_grouped(F, y, groups, lams=(0.1, 1.0, 10.0, 100.0), n_folds: int = 5, rng=None) -> float:
    """Grouped K-fold CV on the pooled row log loss."""
    folds = group_folds(groups, n_folds, rng)
    best, best_l = np.inf, lams[0]
    for lam in lams:
        tot = 0.0
        for f in range(n_folds):
            te = folds == f
            if te.sum() == 0 or len(np.unique(y[~te])) < 2:
                continue
            m = TimeCalibrator(lam).fit(F[~te], y[~te])
            tot += log_loss(y[te], m.predict(F[te])) * te.sum()
        if tot < best:
            best, best_l = tot, lam
    return best_l


def group_folds(groups, n_folds: int, rng=None) -> np.ndarray:
    """Assign whole groups to folds (random, balanced by number of groups)."""
    rng = np.random.default_rng(0) if rng is None else rng
    ug = np.unique(groups)
    perm = rng.permutation(len(ug))
    fold_of = {ug[j]: i % n_folds for i, j in enumerate(perm)}
    return np.array([fold_of[g] for g in groups])


def grouped_oof_predictions(F, y, groups, n_folds: int = 5, rng=None, inner_folds: int = 4,
                            lams=(0.1, 1.0, 10.0, 100.0)):
    """Out-of-fold calibrated probabilities (nested CV: lambda chosen inside each training fold).

    Returns (p_oof, chosen lambdas, fold index per row)."""
    rng = np.random.default_rng(0) if rng is None else rng
    folds = group_folds(groups, n_folds, rng)
    p = np.full(len(y), np.nan)
    chosen = []
    for f in range(n_folds):
        te = folds == f
        tr = ~te
        lam = select_lambda_grouped(F[tr], y[tr], groups[tr], lams, inner_folds, rng)
        chosen.append(lam)
        p[te] = TimeCalibrator(lam).fit(F[tr], y[tr]).predict(F[te])
    return p, chosen, folds
