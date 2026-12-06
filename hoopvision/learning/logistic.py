r"""L2-regularised logistic regression by Newton's method (IRLS), from scratch.

Model:  p_i = sigma(w^T x_i + b),   sigma(z) = 1 / (1 + e^{-z}).
Penalised negative log-likelihood (cross-entropy + ridge; b unpenalised):

    L(w, b) = -sum_i [ y_i log p_i + (1 - y_i) log(1 - p_i) ] + (lambda/2) |w|^2 .

Gradient and Hessian, with X~ = [1, X] and Lambda = diag(0, lambda, ..., lambda):

    grad = X~^T (p - y) + Lambda beta ,
    Hess = X~^T W X~ + Lambda ,    W = diag(p_i (1 - p_i)) .

L is strictly convex for lambda > 0, so Newton's iteration
    beta <- beta - Hess^{-1} grad
converges quadratically; written as weighted least squares with working response
z = X~ beta + W^{-1}(y - p) it is IRLS.  We add a backtracking line search for
safety under (quasi-)separation.

Inference.  At the optimum, Hess^{-1} is the (Laplace / Wald) covariance of
beta, giving standard errors and Wald z-tests.  For nested models, the
likelihood-ratio statistic  2 (ll_full - ll_reduced)  is asymptotically
chi-square with (difference in parameters) dof (Wilks' theorem) -- the test
of whether trajectory features add information beyond shot location.

Log-sum-exp safe forms:  log sigma(z) = -log(1 + e^{-z}) = -logaddexp(0, -z).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


def sigmoid(z):
    return np.where(z >= 0, 1 / (1 + np.exp(-np.abs(z))), np.exp(-np.abs(z)) / (1 + np.exp(-np.abs(z))))


@dataclass
class LogisticRegression:
    lam: float = 1.0
    max_iter: int = 100
    tol: float = 1e-10
    standardize: bool = True

    def _design(self, X):
        X = np.asarray(X, float)
        if self.standardize:
            X = (X - self.mu_) / self.sd_
        return np.column_stack([np.ones(len(X)), X])

    def fit(self, X, y, sample_weight=None):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.mu_ = X.mean(0) if self.standardize else 0
        self.sd_ = np.where(X.std(0) > 1e-12, X.std(0), 1.0) if self.standardize else 1
        A = self._design(X)
        sw = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        n, d = A.shape
        Lam = self.lam * np.eye(d)
        Lam[0, 0] = 0.0
        beta = np.zeros(d)
        beta[0] = np.log((y.mean() + 1e-3) / (1 - y.mean() + 1e-3))

        def objective(b):
            z = A @ b
            return float(np.sum(sw * (np.logaddexp(0, z) - y * z)) + 0.5 * b @ Lam @ b)

        f = objective(beta)
        for it in range(self.max_iter):
            p = sigmoid(A @ beta)
            g = A.T @ (sw * (p - y)) + Lam @ beta
            Hm = A.T @ (A * (sw * p * (1 - p))[:, None]) + Lam + 1e-12 * np.eye(d)
            step = np.linalg.solve(Hm, g)
            dec = float(g @ step)  # Newton decrement^2
            t = 1.0
            while True:
                nb = beta - t * step
                fn = objective(nb)
                if fn <= f - 0.25 * t * dec or t < 1e-8:
                    break
                t *= 0.5
            beta, f = nb, fn
            if dec / 2 < self.tol:
                break
        self.coef_, self.n_iter_ = beta, it + 1
        p = sigmoid(A @ beta)
        self.hessian_ = A.T @ (A * (sw * p * (1 - p))[:, None]) + Lam
        self.loglik_ = float(np.sum(sw * (y * np.log(np.clip(p, 1e-15, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-15, 1)))))
        return self

    def decision_function(self, X):
        return self._design(X) @ self.coef_

    def predict_proba(self, X):
        return sigmoid(self.decision_function(X))

    def predict(self, X, thr=0.5):
        return (self.predict_proba(X) >= thr).astype(int)

    def summary(self, names=None) -> list[dict]:
        cov = np.linalg.inv(self.hessian_)
        se = np.sqrt(np.diag(cov))
        z = self.coef_ / se
        pv = 2 * stats.norm.sf(np.abs(z))
        names = ["(intercept)"] + list(names or [f"x{i}" for i in range(len(self.coef_) - 1)])
        return [{"name": n, "coef": c, "se": s, "z": zz, "p": p}
                for n, c, s, zz, p in zip(names, self.coef_, se, z, pv)]


def likelihood_ratio_test(ll_reduced: float, ll_full: float, df: int) -> tuple[float, float]:
    G = 2 * (ll_full - ll_reduced)
    return G, float(stats.chi2.sf(G, df))


def select_lambda(X, y, groups, lams=(1e-3, 1e-2, 0.1, 1, 10, 100)) -> float:
    """Grouped (leave-one-session-out) CV on log loss."""
    from .metrics import log_loss
    best, best_l = np.inf, lams[0]
    for l in lams:
        losses = []
        for g in np.unique(groups):
            tr, te = groups != g, groups == g
            if len(np.unique(y[tr])) < 2:
                continue
            m = LogisticRegression(lam=l).fit(X[tr], y[tr])
            losses.append(log_loss(y[te], m.predict_proba(X[te])) * te.sum())
        tot = np.sum(losses)
        if tot < best:
            best, best_l = tot, l
    return best_l
