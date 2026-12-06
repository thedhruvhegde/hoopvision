r"""Planar homographies: normalised DLT, geometric refinement, RANSAC.

A plane-to-image homography maps  x' ~ H x  with H in PGL(3) (8 dof).
Writing  x' = (u, v, 1)  and taking the cross product  x' x (H x) = 0  gives two
independent linear equations per correspondence in the 9 entries h = vec(H):

    [ 0^T      -x^T     v x^T ] h = 0
    [ x^T       0^T    -u x^T ] h = 0

Stacking n >= 4 correspondences gives A h = 0, solved (subject to |h| = 1) by
the right singular vector of A with the smallest singular value.

Hartley normalisation.  The DLT is not invariant to the image coordinate
frame; conditioning A by translating each point set to zero mean and scaling
it so the mean distance to the origin is sqrt(2) makes the result invariant to
similarity transforms and dramatically better conditioned:
    H = T'^{-1} H_norm T .

Geometric refinement minimises the symmetric transfer error
    sum_i d(x'_i, H x_i)^2 + d(x_i, H^{-1} x'_i)^2
with Levenberg-Marquardt over the 8 free parameters (h_33 fixed by scale).
"""
from __future__ import annotations

import numpy as np

from ..optim.lm import levenberg_marquardt
from .ransac import RansacResult, ransac


def to_h(x: np.ndarray) -> np.ndarray:
    return np.column_stack([x, np.ones(len(x))])


def from_h(xh: np.ndarray) -> np.ndarray:
    return xh[:, :-1] / xh[:, -1:]


def apply_h(H: np.ndarray, x: np.ndarray) -> np.ndarray:
    return from_h(to_h(np.atleast_2d(x)) @ H.T)


def normalisation_transform(x: np.ndarray) -> np.ndarray:
    """Similarity T with  mean(T x) = 0  and  mean |T x| = sqrt(2)."""
    mu = x.mean(axis=0)
    d = np.linalg.norm(x - mu, axis=1).mean()
    s = np.sqrt(2) / max(d, 1e-12)
    return np.array([[s, 0, -s * mu[0]], [0, s, -s * mu[1]], [0, 0, 1.0]])


def dlt_homography(src: np.ndarray, dst: np.ndarray, normalise: bool = True) -> np.ndarray:
    """Direct linear transform for H with  dst ~ H src.  Needs >= 4 points."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if len(src) < 4:
        raise ValueError("homography needs at least 4 correspondences")
    T1 = normalisation_transform(src) if normalise else np.eye(3)
    T2 = normalisation_transform(dst) if normalise else np.eye(3)
    x = to_h(src) @ T1.T
    xp = to_h(dst) @ T2.T
    n = len(x)
    A = np.zeros((2 * n, 9))
    u, v, w = xp[:, 0], xp[:, 1], xp[:, 2]
    A[0::2, 3:6] = -w[:, None] * x
    A[0::2, 6:9] = v[:, None] * x
    A[1::2, 0:3] = w[:, None] * x
    A[1::2, 6:9] = -u[:, None] * x
    _, _, Vt = np.linalg.svd(A)
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(T2) @ Hn @ T1
    return H / H[2, 2] if abs(H[2, 2]) > 1e-12 else H / np.linalg.norm(H)


def transfer_error(H: np.ndarray, src: np.ndarray, dst: np.ndarray, symmetric: bool = True) -> np.ndarray:
    """Per-point (symmetric) transfer error in pixels."""
    e = np.linalg.norm(apply_h(H, src) - dst, axis=1)
    if not symmetric:
        return e
    eb = np.linalg.norm(apply_h(np.linalg.inv(H), dst) - src, axis=1)
    return np.sqrt(0.5 * (e ** 2 + eb ** 2))


def refine_homography(H0: np.ndarray, src: np.ndarray, dst: np.ndarray, iters: int = 50) -> np.ndarray:
    """Minimise the forward transfer error with LM (8 params; H[2,2] = 1)."""
    H0 = H0 / H0[2, 2]

    def unpack(p):
        return np.append(p, 1.0).reshape(3, 3)

    def resid(p):
        return (apply_h(unpack(p), src) - dst).ravel()

    def jac(p):
        H = unpack(p)
        xh = to_h(src)
        w = xh @ H[2]
        u = (xh @ H[0]) / w
        v = (xh @ H[1]) / w
        J = np.zeros((2 * len(src), 9))
        J[0::2, 0:3] = xh / w[:, None]
        J[0::2, 6:9] = -u[:, None] * xh / w[:, None]
        J[1::2, 3:6] = xh / w[:, None]
        J[1::2, 6:9] = -v[:, None] * xh / w[:, None]
        return J[:, :8]

    res = levenberg_marquardt(resid, H0.ravel()[:8], jac, max_iters=iters)
    return unpack(res.x)


def ransac_homography(src: np.ndarray, dst: np.ndarray, threshold: float = 3.0,
                      confidence: float = 0.999, rng=None) -> tuple[np.ndarray, RansacResult]:
    """Robust homography: DLT in RANSAC, then LM refinement on the inliers."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)

    def degenerate(idx):
        # three collinear points in a minimal sample make the DLT rank-deficient
        p = src[idx]
        for i in range(4):
            q = np.delete(p, i, axis=0)
            a, b = q[1] - q[0], q[2] - q[0]
            if abs(a[0] * b[1] - a[1] * b[0]) < 1e-9:
                return True
        return False

    res = ransac(len(src), 4,
                 fit=lambda idx: dlt_homography(src[idx], dst[idx]),
                 residuals=lambda H: transfer_error(H, src, dst),
                 threshold=threshold, confidence=confidence, rng=rng, degenerate=degenerate)
    inl = res.inliers
    H = refine_homography(res.model, src[inl], dst[inl]) if inl.sum() >= 5 else res.model
    return H, res
