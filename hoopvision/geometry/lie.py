r"""Rotations: the Lie group SO(3) and its algebra so(3).

A rotation is parameterised by an axis-angle vector  w = theta * a  (|a| = 1).
The exponential map is Rodrigues' formula

    exp([w]_x) = I + sin(theta)/theta [w]_x + (1 - cos(theta))/theta^2 [w]_x^2 ,

and the logarithm inverts it using  cos(theta) = (tr R - 1)/2  and the
skew-symmetric part  (R - R^T)/2 = sin(theta) [a]_x .

For optimisation on the manifold we use *left* perturbations
    R  <-  exp([d]_x) R ,
for which the derivative of a rotated point is simply
    d(R X)/d d  =  -[R X]_x                                    (at d = 0).
"""
from __future__ import annotations

import numpy as np

_EPS = 1e-12


def hat(w: np.ndarray) -> np.ndarray:
    """Skew-symmetric (cross-product) matrix:  hat(w) @ v == np.cross(w, v)."""
    wx, wy, wz = w
    return np.array([[0.0, -wz, wy], [wz, 0.0, -wx], [-wy, wx, 0.0]])


def vee(W: np.ndarray) -> np.ndarray:
    """Inverse of :func:`hat`."""
    return np.array([W[2, 1], W[0, 2], W[1, 0]])


def exp_so3(w: np.ndarray) -> np.ndarray:
    """Rodrigues' formula, with a Taylor expansion near theta = 0."""
    w = np.asarray(w, dtype=float)
    th2 = float(w @ w)
    W = hat(w)
    if th2 < 1e-10:
        # sin(t)/t ~ 1 - t^2/6,  (1-cos t)/t^2 ~ 1/2 - t^2/24
        A, B = 1.0 - th2 / 6.0, 0.5 - th2 / 24.0
    else:
        th = np.sqrt(th2)
        A, B = np.sin(th) / th, (1.0 - np.cos(th)) / th2
    return np.eye(3) + A * W + B * (W @ W)


def log_so3(R: np.ndarray) -> np.ndarray:
    """Axis-angle vector of a rotation matrix, robust for theta near 0 and pi."""
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    th = np.arccos(c)
    if th < 1e-6:
        return vee(R - R.T) / 2.0  # first order: R ~ I + [w]_x
    if np.pi - th < 1e-4:
        # Near pi, R ~ 2 a a^T - I; take the best-conditioned column of R + I.
        M = (R + np.eye(3)) / 2.0
        k = int(np.argmax(np.diag(M)))
        a = M[:, k] / np.sqrt(max(M[k, k], _EPS))
        a /= np.linalg.norm(a)
        # fix the sign using the (small) antisymmetric part
        s = vee(R - R.T)
        if s @ a < 0:
            a = -a
        return th * a
    return th / (2.0 * np.sin(th)) * vee(R - R.T)


def left_jacobian_so3(w: np.ndarray) -> np.ndarray:
    r"""Left Jacobian J_l(w) of SO(3):  exp(w + dw) ~ exp(J_l(w) dw) exp(w).

    J_l = I + (1 - cos t)/t^2 [w]_x + (t - sin t)/t^3 [w]_x^2 .
    """
    th2 = float(w @ w)
    W = hat(w)
    if th2 < 1e-10:
        return np.eye(3) + 0.5 * W + (W @ W) / 6.0
    th = np.sqrt(th2)
    return np.eye(3) + (1 - np.cos(th)) / th2 * W + (th - np.sin(th)) / (th2 * th) * (W @ W)


def project_to_so3(M: np.ndarray) -> np.ndarray:
    """Closest rotation in Frobenius norm (orthogonal Procrustes):  U diag(1,1,det) V^T."""
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def look_at(eye: np.ndarray, target: np.ndarray, up=(0.0, 0.0, 1.0)) -> tuple[np.ndarray, np.ndarray]:
    """World-to-camera (R, t) for a camera at `eye` looking at `target`.

    Camera convention (OpenCV): +z forward, +x right, +y down in the image.
    """
    eye, target, up = (np.asarray(v, float) for v in (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-9:
        x = np.cross(z, [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])  # rows are camera axes expressed in world coordinates
    t = -R @ eye
    return R, t
