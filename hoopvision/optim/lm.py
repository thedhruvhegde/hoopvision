r"""Levenberg-Marquardt for nonlinear least squares  min_x  1/2 |r(x)|^2 .

At each iterate we solve the damped normal equations

    (J^T J + mu D) dx = -J^T r ,        D = diag(J^T J)   (Marquardt scaling)

and accept the step if the actual reduction agrees with the reduction predicted
by the local quadratic model.  With gain ratio

    rho = (F(x) - F(x + dx)) / (L(0) - L(dx)),   L(0)-L(dx) = 1/2 dx^T (mu D dx - J^T r),

the damping is updated with Nielsen's rule (Madsen, Nielsen & Tingleff 2004):
    accept:  mu <- mu * max(1/3, 1 - (2 rho - 1)^3),  nu <- 2
    reject:  mu <- mu * nu,  nu <- 2 nu .
mu -> 0 recovers Gauss-Newton; mu -> inf gives a short gradient-descent step.

A `retract` hook supports optimisation on manifolds (e.g. rotations): the step
dx lives in the tangent space and x_new = retract(x, dx).

At the optimum the parameter covariance under i.i.d. Gaussian residual noise
of variance s^2 is approximated by  Sigma = s^2 (J^T J)^{-1}  with
s^2 = |r|^2 / (m - n).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class LMResult:
    x: np.ndarray
    cost: float               # 1/2 |r|^2
    n_iters: int
    converged: bool
    jacobian: np.ndarray
    residuals: np.ndarray

    def covariance(self, sigma2: float | None = None) -> np.ndarray:
        """Gauss-Newton covariance estimate (pseudo-inverse for robustness)."""
        J, r = self.jacobian, self.residuals
        m, n = J.shape
        if sigma2 is None:
            sigma2 = float(r @ r) / max(m - n, 1)
        return sigma2 * np.linalg.pinv(J.T @ J)


def numerical_jacobian(fun: Callable, x: np.ndarray, eps: float = 1e-6,
                       retract: Callable | None = None) -> np.ndarray:
    """Central differences, step scaled with |x_j|."""
    x = np.asarray(x, float)
    r0 = fun(x)
    J = np.zeros((len(r0), len(x)))
    for j in range(len(x)):
        h = eps * max(1.0, abs(x[j])) if retract is None else eps
        e = np.zeros(len(x))
        e[j] = h
        xp = retract(x, e) if retract else x + e
        xm = retract(x, -e) if retract else x - e
        J[:, j] = (fun(xp) - fun(xm)) / (2 * h)
    return J


def levenberg_marquardt(fun: Callable[[np.ndarray], np.ndarray],
                        x0: np.ndarray,
                        jac: Callable[[np.ndarray], np.ndarray] | None = None,
                        retract: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
                        max_iters: int = 100,
                        mu0: float = 1e-3,
                        tol_grad: float = 1e-10,
                        tol_step: float = 1e-12,
                        tol_cost: float = 1e-14,
                        loss: str = "l2",
                        loss_scale: float = 1.0) -> LMResult:
    """Minimise 1/2 sum rho(r_i^2) with optional robust loss ('l2', 'huber', 'cauchy').

    Robust losses are handled with iteratively reweighted least squares: each
    residual row is scaled by sqrt(w_i), w_i = rho'(r_i^2) (Triggs et al. 2000,
    first-order correction), so that the same LM machinery applies.
    """
    x = np.asarray(x0, float).copy()
    jac = jac or (lambda z: numerical_jacobian(fun, z, retract=retract))
    step = retract or (lambda z, d: z + d)

    def weights(r):
        if loss == "l2":
            return np.ones_like(r)
        s = (r / loss_scale) ** 2
        if loss == "huber":
            return np.where(s <= 1, 1.0, 1.0 / np.sqrt(s))
        if loss == "cauchy":
            return 1.0 / (1.0 + s)
        raise ValueError(loss)

    def robust_cost(r):
        if loss == "l2":
            return 0.5 * float(r @ r)
        s = (r / loss_scale) ** 2
        if loss == "huber":
            rho = np.where(s <= 1, s, 2 * np.sqrt(s) - 1)
        else:
            rho = np.log1p(s)
        return 0.5 * loss_scale ** 2 * float(rho.sum())

    r = fun(x)
    F = robust_cost(r)
    J = jac(x)
    mu, nu = None, 2.0
    converged = False
    it = 0
    for it in range(1, max_iters + 1):
        w = np.sqrt(weights(r))
        Jw, rw = J * w[:, None], r * w
        A = Jw.T @ Jw
        g = Jw.T @ rw
        if np.max(np.abs(g)) < tol_grad:
            converged = True
            break
        D = np.diag(np.maximum(np.diag(A), 1e-12))
        if mu is None:
            mu = mu0  # relative to the Marquardt-scaled diagonal D
        while True:
            try:
                dx = np.linalg.solve(A + mu * D, -g)
            except np.linalg.LinAlgError:
                mu *= nu
                nu *= 2
                continue
            if np.linalg.norm(dx) < tol_step * (np.linalg.norm(x) + tol_step):
                converged = True
                break
            x_new = step(x, dx)
            r_new = fun(x_new)
            F_new = robust_cost(r_new)
            pred = 0.5 * float(dx @ (mu * D @ dx - g))
            rho = (F - F_new) / pred if pred > 0 else -1.0
            if rho > 0:
                dF = F - F_new
                x, r, F = x_new, r_new, F_new
                J = jac(x)
                mu *= max(1 / 3, 1 - (2 * rho - 1) ** 3)
                nu = 2.0
                if dF < tol_cost * max(F, 1e-30) or F < 1e-30:
                    converged = True
                break
            mu *= nu
            nu *= 2
            if mu > 1e16:
                converged = True
                break
        if converged:
            break
    return LMResult(x, F, it, converged, J, r)
