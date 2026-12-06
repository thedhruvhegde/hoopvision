r"""Conics: direct ellipse fitting, projection of circles, and conic distances.

A conic is the zero set of  x^T C x = 0  with x = (u, v, 1) and C symmetric:
    a u^2 + b uv + c v^2 + d u + e v + f = 0,
    C = [[a, b/2, d/2], [b/2, c, e/2], [d/2, e/2, f]] .

Under a homography x' = H x a conic transforms *contravariantly*:
    C' = H^{-T} C H^{-1} .
The rim is a circle of radius R centred at the origin of the horizontal plane
z = h_rim, i.e. the conic  C_0 = diag(1, 1, -R^2)  in plane coordinates, so its
image is  C = H_rim^{-T} C_0 H_rim^{-1}  with  H_rim = K [r_1, r_2, h r_3 + t].

Direct least-squares ellipse fit (Fitzgibbon, Pilu & Fisher 1999) in the
numerically stable form of Halir & Flusser (1998): minimise |D a|^2 subject to
the ellipse-specific constraint 4ac - b^2 = 1, a generalised eigenproblem
whose unique positive eigenvalue gives the solution.

Sampson distance (first-order geometric distance) of a point x to a conic:
    d_S(x) = (x^T C x) / (2 |[C x]_{1:2}|) .
"""
from __future__ import annotations

import numpy as np


def conic_from_params(p: np.ndarray) -> np.ndarray:
    a, b, c, d, e, f = p
    return np.array([[a, b / 2, d / 2], [b / 2, c, e / 2], [d / 2, e / 2, f]])


def params_from_conic(C: np.ndarray) -> np.ndarray:
    return np.array([C[0, 0], 2 * C[0, 1], C[1, 1], 2 * C[0, 2], 2 * C[1, 2], C[2, 2]])


def fit_ellipse_direct(pts: np.ndarray) -> np.ndarray:
    """Halir-Flusser stable direct ellipse fit. Returns conic matrix C (|C|_F = 1)."""
    pts = np.asarray(pts, float)
    # condition the data (the fit is not similarity invariant)
    mu = pts.mean(0)
    s = np.sqrt(2) / np.linalg.norm(pts - mu, axis=1).mean()
    x, y = ((pts - mu) * s).T
    D1 = np.column_stack([x * x, x * y, y * y])
    D2 = np.column_stack([x, y, np.ones_like(x)])
    S1, S2, S3 = D1.T @ D1, D1.T @ D2, D2.T @ D2
    T = -np.linalg.solve(S3, S2.T)
    M = S1 + S2 @ T
    C1inv = np.array([[0, 0, 0.5], [0, -1, 0], [0.5, 0, 0]])  # inverse of constraint
    M = C1inv @ M
    w, V = np.linalg.eig(M)
    V = np.real(V)
    cond = 4 * V[0] * V[2] - V[1] ** 2
    k = np.flatnonzero(cond > 0)
    if len(k) == 0:
        raise RuntimeError("no ellipse solution")
    a1 = V[:, k[0]]
    p = np.concatenate([a1, T @ a1])
    C = conic_from_params(p)
    Tn = np.array([[s, 0, -s * mu[0]], [0, s, -s * mu[1]], [0, 0, 1]])
    C = Tn.T @ C @ Tn  # undo conditioning: x_n = Tn x  =>  C = Tn^T C_n Tn
    return C / np.linalg.norm(C)


def sampson_distance(C: np.ndarray, pts: np.ndarray) -> np.ndarray:
    xh = np.column_stack([pts, np.ones(len(pts))])
    Cx = xh @ C.T
    num = np.sum(xh * Cx, axis=1)
    den = 2 * np.linalg.norm(Cx[:, :2], axis=1)
    return num / np.maximum(den, 1e-12)


def ellipse_geometry(C: np.ndarray) -> dict:
    """Centre, semi-axes and orientation of an ellipse conic."""
    A = C[:2, :2]
    bvec = C[:2, 2]
    center = -np.linalg.solve(A, bvec)
    # value of the quadratic form at the centre:  x^T C x = f + b^T c
    k = -(C[2, 2] + bvec @ center)
    w, V = np.linalg.eigh(A / k)
    if np.any(w <= 0):
        raise ValueError("conic is not a real ellipse")
    axes = 1 / np.sqrt(w)
    order = np.argsort(-axes)
    axes, V = axes[order], V[:, order]
    angle = np.arctan2(V[1, 0], V[0, 0])
    return {"center": center, "axes": axes, "angle": angle}


def sample_ellipse(C: np.ndarray, n: int = 64) -> np.ndarray:
    g = ellipse_geometry(C)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    a, b = g["axes"]
    ca, sa = np.cos(g["angle"]), np.sin(g["angle"])
    x, y = a * np.cos(th), b * np.sin(th)
    return np.column_stack([g["center"][0] + ca * x - sa * y, g["center"][1] + sa * x + ca * y])


def plane_homography(K, R, t, plane_origin, e1, e2) -> np.ndarray:
    """Homography from 2-D coordinates (s1, s2) on the world plane
    X = o + s1 e1 + s2 e2  to the image:  H = K [R e1, R e2, R o + t]."""
    return K @ np.column_stack([R @ e1, R @ e2, R @ plane_origin + t])


def project_circle(K, R, t, center, radius, normal_axis: str = "z") -> np.ndarray:
    """Image conic of a circle lying in a plane perpendicular to a world axis."""
    axes = {"z": (np.array([1., 0, 0]), np.array([0., 1, 0])),
            "y": (np.array([1., 0, 0]), np.array([0., 0, 1])),
            "x": (np.array([0., 1, 0]), np.array([0., 0, 1]))}[normal_axis]
    H = plane_homography(K, R, t, np.asarray(center, float), *axes)
    C0 = np.diag([1.0, 1.0, -radius ** 2])
    Hi = np.linalg.inv(H)
    C = Hi.T @ C0 @ Hi
    return C / np.linalg.norm(C)


def distance_to_projected_circle(cam, center, radius, pts, n: int = 256) -> np.ndarray:
    r"""Exact-in-the-limit geometric distance from image points to the image of a
    3-D horizontal circle: project a dense polyline of the circle and take the
    point-to-segment distance to the nearest edge (ICP-style).  Unlike the
    Sampson approximation, this stays accurate far from very thin ellipses
    (rims seen nearly edge-on), which otherwise create spurious local minima."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    P = np.column_stack([center[0] + radius * np.cos(a), center[1] + radius * np.sin(a), np.full(n, center[2])])
    Q = cam.project(P)
    A, B = Q, np.roll(Q, -1, axis=0)
    AB = B - A
    L2 = np.maximum(np.sum(AB ** 2, 1), 1e-12)
    AP = pts[:, None, :] - A[None]
    u = np.clip(np.einsum("nmk,mk->nm", AP, AB) / L2, 0, 1)
    D = np.linalg.norm(AP - u[..., None] * AB[None], axis=2)
    return D.min(axis=1)
