r"""Hough transform for lines + total-least-squares line refinement.

Line in normal form:  x cos(t) + y sin(t) = rho ,  t in [0, pi), rho in R.
Each edge pixel votes for the sinusoid  rho(t) = x cos t + y sin t  in the
(t, rho) accumulator; collinear pixels' sinusoids meet at a common cell.
Votes are cast with np.add.at (unbuffered scatter-add).  Peaks are found with
non-maximum suppression on the accumulator.

Total least squares.  Hough is quantised; refine each line from its supporting
pixels by minimising the sum of squared *orthogonal* distances.  The optimal
line passes through the centroid mu and its normal n is the eigenvector of the
scatter matrix S = sum (x_i - mu)(x_i - mu)^T with the SMALLEST eigenvalue
(Rayleigh quotient: n^T S n is the residual).  Homogeneous line l = (n, -n.mu);
two lines meet at the point  x ~ l_1 x l_2 .
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def hough_lines(edges: np.ndarray, n_theta: int = 360, rho_res: float = 1.0,
                top_k: int = 30, min_votes: int = 20, nms_size: int = 9, weights=None):
    ys, xs = np.nonzero(edges)
    h, w = edges.shape
    diag = np.hypot(h, w)
    thetas = np.linspace(0, np.pi, n_theta, endpoint=False)
    n_rho = int(np.ceil(2 * diag / rho_res)) + 1
    acc = np.zeros((n_rho, n_theta))
    cos_t, sin_t = np.cos(thetas), np.sin(thetas)
    wts = np.ones(len(xs)) if weights is None else weights[ys, xs]
    for j in range(n_theta):
        rho = xs * cos_t[j] + ys * sin_t[j]
        idx = np.round((rho + diag) / rho_res).astype(int)
        np.add.at(acc[:, j], idx, wts)
    mx = ndimage.maximum_filter(acc, size=nms_size, mode="wrap")
    peaks = np.argwhere((acc == mx) & (acc >= min_votes))
    order = np.argsort(-acc[peaks[:, 0], peaks[:, 1]])[:top_k]
    peaks = peaks[order]
    return np.column_stack([peaks[:, 0] * rho_res - diag, thetas[peaks[:, 1]], acc[peaks[:, 0], peaks[:, 1]]])


def line_to_homog(rho: float, theta: float) -> np.ndarray:
    return np.array([np.cos(theta), np.sin(theta), -rho])


def fit_line_tls(pts: np.ndarray) -> np.ndarray:
    mu = pts.mean(0)
    S = (pts - mu).T @ (pts - mu)
    w, V = np.linalg.eigh(S)
    n = V[:, 0]
    return np.array([n[0], n[1], -n @ mu])


def point_line_distance(l: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return np.abs(pts @ l[:2] + l[2]) / np.linalg.norm(l[:2])


def refine_line(l: np.ndarray, edge_pts: np.ndarray, tol: float = 2.0, iters: int = 3,
                extent: tuple | None = None) -> tuple[np.ndarray, int]:
    """Iteratively re-fit a line to edge points within `tol` px of it."""
    l = l / np.linalg.norm(l[:2])
    n_sup = 0
    for _ in range(iters):
        d = point_line_distance(l, edge_pts)
        sel = d < tol
        if extent is not None:
            sel &= (edge_pts[:, 0] >= extent[0]) & (edge_pts[:, 0] <= extent[2]) & \
                   (edge_pts[:, 1] >= extent[1]) & (edge_pts[:, 1] <= extent[3])
        if sel.sum() < 5:
            break
        l = fit_line_tls(edge_pts[sel])
        n_sup = int(sel.sum())
    return l, n_sup


def intersect(l1: np.ndarray, l2: np.ndarray) -> np.ndarray:
    x = np.cross(l1, l2)
    return x[:2] / x[2] if abs(x[2]) > 1e-12 else np.array([np.nan, np.nan])
