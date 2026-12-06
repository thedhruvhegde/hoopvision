r"""Generic RANSAC (Fischler & Bolles, 1981) with adaptive termination.

If a fraction w of the data are inliers and a minimal sample has s points, the
probability that N independent samples all contain at least one outlier is
(1 - w^s)^N.  Requiring this to be below 1 - p (p = desired confidence) gives

    N  >=  log(1 - p) / log(1 - w^s) ,

which we re-evaluate every time a better consensus set is found, using the
current best inlier ratio as the (conservative) estimate of w.

Scoring uses the MSAC cost (Torr & Zisserman 2000) -- a truncated quadratic
    rho(e) = min(e^2, T^2)
which is strictly better than counting inliers because it also ranks models
by how well they fit their inliers.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class RansacResult:
    model: object
    inliers: np.ndarray
    n_iters: int
    cost: float


def required_iterations(inlier_ratio: float, sample_size: int, confidence: float = 0.999) -> int:
    w_s = inlier_ratio ** sample_size
    if w_s <= 0:
        return np.iinfo(np.int32).max
    if w_s >= 1:
        return 1
    return int(np.ceil(np.log(1 - confidence) / np.log(1 - w_s)))


def ransac(n_data: int,
           sample_size: int,
           fit: Callable[[np.ndarray], object | None],
           residuals: Callable[[object], np.ndarray],
           threshold: float,
           max_iters: int = 2000,
           confidence: float = 0.999,
           refit: Callable[[np.ndarray], object | None] | None = None,
           rng: np.random.Generator | None = None,
           degenerate: Callable[[np.ndarray], bool] | None = None) -> RansacResult:
    """Run MSAC.

    fit(idx)        -> model from a minimal sample of indices (or None)
    residuals(m)    -> per-datum residual magnitudes (same units as threshold)
    refit(idx)      -> model from all inliers (defaults to fit)
    """
    rng = np.random.default_rng(0) if rng is None else rng
    if n_data < sample_size:
        raise ValueError(f"need at least {sample_size} data, got {n_data}")
    T2 = threshold ** 2
    best_cost, best_model, best_inl = np.inf, None, np.zeros(n_data, bool)
    n_needed, it = max_iters, 0
    while it < min(n_needed, max_iters):
        it += 1
        idx = rng.choice(n_data, sample_size, replace=False)
        if degenerate is not None and degenerate(idx):
            continue
        model = fit(idx)
        if model is None:
            continue
        e2 = residuals(model) ** 2
        cost = float(np.minimum(e2, T2).sum())
        if cost < best_cost:
            best_cost, best_model, best_inl = cost, model, e2 < T2
            n_needed = required_iterations(best_inl.mean(), sample_size, confidence)
    if best_model is None:
        raise RuntimeError("RANSAC failed to find any model")
    # Local optimisation: re-estimate from the consensus set and iterate to a fixed point.
    refit = refit or fit
    for _ in range(5):
        if best_inl.sum() < sample_size:
            break
        m = refit(np.flatnonzero(best_inl))
        if m is None:
            break
        e2 = residuals(m) ** 2
        inl = e2 < T2
        cost = float(np.minimum(e2, T2).sum())
        if cost > best_cost + 1e-12:
            break
        converged = np.array_equal(inl, best_inl)
        best_model, best_inl, best_cost = m, inl, cost
        if converged:
            break
    return RansacResult(best_model, best_inl, it, best_cost)
