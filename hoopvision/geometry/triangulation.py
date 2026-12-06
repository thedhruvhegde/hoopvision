r"""Two-view (and n-view) triangulation for pseudo-ground-truth 3-D trajectories.

Linear (DLT) triangulation.  For each view j with rows p_j^{1,2,3} of P_j,
    u_j (p_j^3 . X) - p_j^1 . X = 0 ,   v_j (p_j^3 . X) - p_j^2 . X = 0 ,
giving A X = 0 (X homogeneous), solved by SVD.

The algebraic error is not the reprojection error; we refine with Gauss-Newton
on   sum_j |pi_j(X) - x_j|^2 .  The posterior covariance of X is approximately
(J^T Sigma_x^{-1} J)^{-1}, which shows how triangulation accuracy degrades as
the angle between the rays shrinks (the "baseline" term).

Also: midpoint method and the triangulation angle, plus temporal
synchronisation of two unsynchronised phones by searching the sub-frame time
offset that minimises the triangulation residual of a smooth trajectory.
"""
from __future__ import annotations

import numpy as np

from .camera import Camera


def triangulate_dlt(cams: list[Camera], uvs: list[np.ndarray]) -> np.ndarray:
    A = []
    for cam, uv in zip(cams, uvs):
        P = cam.P
        u, v = uv
        A.append(u * P[2] - P[0])
        A.append(v * P[2] - P[1])
    _, _, Vt = np.linalg.svd(np.asarray(A))
    X = Vt[-1]
    return X[:3] / X[3]


def triangulate_refine(cams, uvs, X0=None, iters: int = 10, sigma_px: float = 1.0):
    """Gauss-Newton refinement; returns (X, covariance 3x3, rms reprojection error)."""
    X = triangulate_dlt(cams, uvs) if X0 is None else np.asarray(X0, float)
    for _ in range(iters):
        r, J = [], []
        for cam, uv in zip(cams, uvs):
            p, Jp = cam.project_jacobian(X[None])
            r.append(p[0] - uv)
            J.append(Jp[0])
        r, J = np.concatenate(r), np.vstack(J)
        dx = np.linalg.lstsq(J, -r, rcond=None)[0]
        X = X + dx
        if np.linalg.norm(dx) < 1e-10:
            break
    cov = sigma_px ** 2 * np.linalg.pinv(J.T @ J)
    return X, cov, float(np.sqrt(np.mean(r ** 2)))


def triangulate_midpoint(c1: Camera, uv1, c2: Camera, uv2) -> np.ndarray:
    """Midpoint of the common perpendicular of the two viewing rays.

    Rays C1 + s d1, C2 + t d2; minimising |C1 + s d1 - C2 - t d2|^2 gives the
    2x2 normal equations  [[1, -d1.d2], [d1.d2, -1]] [s, t]^T = [-d1.w, -d2.w],
    w = C1 - C2.
    """
    d1, d2 = c1.rays(np.atleast_2d(uv1))[0], c2.rays(np.atleast_2d(uv2))[0]
    C1, C2 = c1.center, c2.center
    w = C1 - C2
    b = d1 @ d2
    den = 1 - b * b
    if den < 1e-12:
        raise ValueError("rays are parallel")
    s = (b * (d2 @ w) - (d1 @ w)) / den
    t = ((d2 @ w) - b * (d1 @ w)) / den
    return 0.5 * ((C1 + s * d1) + (C2 + t * d2))


def triangulation_angle(c1: Camera, c2: Camera, X: np.ndarray) -> float:
    a, b = c1.center - X, c2.center - X
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


def triangulate_track(cams, tracks: list[np.ndarray], sigma_px: float = 1.0):
    """Triangulate synchronised tracks [(T,2) per view] with NaN for missing frames."""
    T = len(tracks[0])
    X = np.full((T, 3), np.nan)
    covs = np.full((T, 3, 3), np.nan)
    for k in range(T):
        sel = [(c, tr[k]) for c, tr in zip(cams, tracks) if np.all(np.isfinite(tr[k]))]
        if len(sel) < 2:
            continue
        cs, us = zip(*sel)
        X[k], covs[k], _ = triangulate_refine(list(cs), list(us), sigma_px=sigma_px)
    return X, covs


def estimate_time_offset(c1, track1, t1, c2, track2, t2, search=(-0.05, 0.05), n=201):
    """Sub-frame synchronisation of two cameras.

    Interpolate track2 linearly at times t1 + delta and pick the delta minimising
    the median triangulation reprojection residual.  The residual is a smooth
    function of delta near the optimum, so we refine with a parabola through the
    three best grid points (vertex = -b/(2a)).
    """
    deltas = np.linspace(*search, n)
    cost = np.full(n, np.inf)
    ok1 = np.all(np.isfinite(track1), axis=1)
    ok2 = np.all(np.isfinite(track2), axis=1)
    for i, d in enumerate(deltas):
        tq = t1[ok1] + d
        m = (tq > t2[ok2].min()) & (tq < t2[ok2].max())
        if m.sum() < 5:
            continue
        u2 = np.column_stack([np.interp(tq[m], t2[ok2], track2[ok2, j]) for j in range(2)])
        u1 = track1[ok1][m]
        res = [triangulate_refine([c1, c2], [a, b], iters=3)[2] for a, b in zip(u1, u2)]
        cost[i] = np.median(res)
    k = int(np.argmin(cost))
    if 0 < k < n - 1 and np.all(np.isfinite(cost[k - 1:k + 2])):
        y0, y1, y2 = cost[k - 1:k + 2]
        den = y0 - 2 * y1 + y2
        if den > 0:
            return float(deltas[k] + 0.5 * (y0 - y2) / den * (deltas[1] - deltas[0]))
    return float(deltas[k])
