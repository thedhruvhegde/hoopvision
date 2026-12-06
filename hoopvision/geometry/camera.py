r"""Pinhole camera model  x ~ K [R | t] X  with analytic Jacobians.

    X_c = R X + t                     (world -> camera)
    u   = f_x X_c/Z_c + c_x ,  v = f_y Y_c/Z_c + c_y

Optionally a 2-coefficient radial distortion (Brown model) on the normalised
coordinates  (x_n, y_n) = (X_c/Z_c, Y_c/Z_c):
    x_d = x_n (1 + k1 r^2 + k2 r^4),  r^2 = x_n^2 + y_n^2 .

Jacobian of the projection with respect to the camera-frame point (no distortion):

    d(u,v)/dX_c = [[f_x/Z, 0, -f_x X/Z^2],
                   [0, f_y/Z, -f_y Y/Z^2]] .
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .lie import exp_so3, hat, log_so3


@dataclass
class Camera:
    K: np.ndarray                     # 3x3 intrinsics
    R: np.ndarray                     # 3x3 world->camera rotation
    t: np.ndarray                     # 3   world->camera translation
    width: int = 1920
    height: int = 1080
    dist: np.ndarray = field(default_factory=lambda: np.zeros(2))  # (k1, k2)

    # ------------------------------------------------------------ properties
    @property
    def f(self) -> float:
        return float(0.5 * (self.K[0, 0] + self.K[1, 1]))

    @property
    def center(self) -> np.ndarray:
        """Optical centre in world coordinates: C = -R^T t."""
        return -self.R.T @ self.t

    @property
    def P(self) -> np.ndarray:
        """3x4 projection matrix K [R | t]."""
        return self.K @ np.hstack([self.R, self.t[:, None]])

    @staticmethod
    def intrinsics(f: float, cx: float, cy: float, fy: float | None = None) -> np.ndarray:
        return np.array([[f, 0.0, cx], [0.0, f if fy is None else fy, cy], [0.0, 0.0, 1.0]])

    def copy(self) -> "Camera":
        return Camera(self.K.copy(), self.R.copy(), self.t.copy(), self.width, self.height, self.dist.copy())

    # ------------------------------------------------------------ projection
    def to_camera(self, X: np.ndarray) -> np.ndarray:
        return np.atleast_2d(X) @ self.R.T + self.t

    def _distort(self, xn: np.ndarray) -> np.ndarray:
        if not np.any(self.dist):
            return xn
        r2 = np.sum(xn ** 2, axis=1, keepdims=True)
        return xn * (1.0 + self.dist[0] * r2 + self.dist[1] * r2 ** 2)

    def _undistort(self, xd: np.ndarray, iters: int = 20) -> np.ndarray:
        """Invert the radial model by fixed-point iteration  x_n = x_d / (1 + k1 r^2 + k2 r^4)."""
        if not np.any(self.dist):
            return xd
        xn = xd.copy()
        for _ in range(iters):
            r2 = np.sum(xn ** 2, axis=1, keepdims=True)
            xn = xd / (1.0 + self.dist[0] * r2 + self.dist[1] * r2 ** 2)
        return xn

    def project(self, X: np.ndarray, return_depth: bool = False):
        Xc = self.to_camera(X)
        Z = Xc[:, 2:3]
        xn = self._distort(Xc[:, :2] / Z)
        uv = xn @ self.K[:2, :2].T + self.K[:2, 2]
        return (uv, Z[:, 0]) if return_depth else uv

    def project_jacobian(self, X: np.ndarray):
        """Return uv (N,2) and d uv / d X_world (N,2,3) for an undistorted camera."""
        Xc = self.to_camera(X)
        Xx, Yy, Z = Xc[:, 0], Xc[:, 1], Xc[:, 2]
        fx, fy = self.K[0, 0], self.K[1, 1]
        J = np.zeros((len(Xc), 2, 3))
        J[:, 0, 0] = fx / Z
        J[:, 0, 2] = -fx * Xx / Z ** 2
        J[:, 1, 1] = fy / Z
        J[:, 1, 2] = -fy * Yy / Z ** 2
        uv = np.column_stack([fx * Xx / Z + self.K[0, 2], fy * Yy / Z + self.K[1, 2]])
        return uv, J @ self.R  # chain rule: d X_c / d X = R

    # ----------------------------------------------------------- back-projection
    def rays(self, uv: np.ndarray) -> np.ndarray:
        """Unit viewing directions in WORLD coordinates for pixels uv, shape (N,3).

        A pixel back-projects to the ray  X(lambda) = C + lambda * R^T K^{-1} [u, v, 1]^T.
        """
        uv = np.atleast_2d(uv)
        xd = (uv - self.K[:2, 2]) / np.diag(self.K)[:2]
        xn = self._undistort(xd)
        d_cam = np.column_stack([xn, np.ones(len(xn))])
        d = d_cam @ self.R  # == (R^T d_cam^T)^T
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def backproject_depth(self, uv: np.ndarray, Z: np.ndarray) -> np.ndarray:
        """World point at camera-frame depth Z along the ray through uv."""
        uv = np.atleast_2d(uv)
        xn = self._undistort((uv - self.K[:2, 2]) / np.diag(self.K)[:2])
        Xc = np.column_stack([xn, np.ones(len(xn))]) * np.asarray(Z, float).reshape(-1, 1)
        return (Xc - self.t) @ self.R  # R^T (X_c - t)

    def in_front(self, X: np.ndarray) -> np.ndarray:
        return self.to_camera(X)[:, 2] > 0

    # ------------------------------------------------------- parameter vectors
    def pose_vector(self) -> np.ndarray:
        return np.concatenate([log_so3(self.R), self.t])

    @staticmethod
    def from_pose_vector(K, x, **kw) -> "Camera":
        return Camera(K, exp_so3(x[:3]), np.asarray(x[3:6], float), **kw)


def pose_jacobian(cam: Camera, X: np.ndarray, with_focal: bool = False):
    r"""Jacobian of the projections of world points w.r.t. a LEFT pose perturbation.

    Parameterisation (manifold update):  R <- exp([d_w]_x) R ,  t <- t + d_t ,
    so that  X_c(d) = exp([d_w]_x) R X + t + d_t  and, at d = 0,

        dX_c/d d_w = -[R X]_x ,   dX_c/d d_t = I .

    NB: the left perturbation rotates about the camera origin; the translation
    increment is independent, which keeps the Jacobian block-sparse.

    Returns uv (N,2) and J (N,2,6) or (N,2,7) with an extra column d uv / d f
    (f_x = f_y = f assumed):  d u / d f = X_c/Z_c ,  d v / d f = Y_c/Z_c.
    """
    Xc = cam.to_camera(X)
    Xx, Yy, Z = Xc[:, 0], Xc[:, 1], Xc[:, 2]
    fx, fy = cam.K[0, 0], cam.K[1, 1]
    Jp = np.zeros((len(Xc), 2, 3))
    Jp[:, 0, 0] = fx / Z
    Jp[:, 0, 2] = -fx * Xx / Z ** 2
    Jp[:, 1, 1] = fy / Z
    Jp[:, 1, 2] = -fy * Yy / Z ** 2
    RX = Xc - cam.t
    Jw = np.einsum("nij,njk->nik", Jp, -np.stack([hat(r) for r in RX]))
    J = np.concatenate([Jw, Jp], axis=2)
    if with_focal:
        Jf = np.stack([Xx / Z, Yy / Z], axis=1)[:, :, None]
        J = np.concatenate([J, Jf], axis=2)
    uv = np.column_stack([fx * Xx / Z + cam.K[0, 2], fy * Yy / Z + cam.K[1, 2]])
    return uv, J
