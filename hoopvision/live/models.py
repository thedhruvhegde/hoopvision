r"""Measurement models  z = h(s) + n,  n ~ N(0, R),  with Jacobians H = dh/ds.

(a) 3-D points (optical tracking such as SportVU).  h(s) = X, H = [I_3, 0],
    R = diag(sigma_x^2, sigma_y^2, sigma_z^2).  The model is linear, so the
    only nonlinearity of the filter is in the drag dynamics.

(b) Calibrated pinhole camera (phone video).  With X_c = R_c X + t_c = (x, y, z):

        h_uv(s) = ( f_x x/z + c_x ,  f_y y/z + c_y ) ,
        d h_uv / d X = [[f_x/z, 0, -f_x x/z^2], [0, f_y/z, -f_y y/z^2]] R_c ,

    optionally augmented by the apparent ball diameter  d = f D / z  with
    d d / d X = -(f D / z^2) r_3^T  (r_3 = third row of R_c).  The velocity
    columns of H are zero.  A single pixel measurement does not observe depth;
    depth (and therefore metric scale) becomes observable only through the
    dynamics -- gravity curves the image track by an amount that depends on
    depth (see physics/ballistic.py) -- so the filter needs a few frames of
    initialisation (estimator.DragEKF.initialise) before its linearisation is
    trustworthy.  The camera is treated as known (its calibration error is not
    in R; it appears as bias and is partly absorbed by process noise).

Each model also exposes ``dof`` (dimension of z) used for chi-square gating
and the NIS test:  NIS = nu^T S^-1 nu ~ chi^2(dof)  under a consistent filter.
"""
from __future__ import annotations

import numpy as np

from .. import constants as C
from ..geometry.camera import Camera


class Point3DModel:
    def __init__(self, sigma: float | np.ndarray = 0.03):
        self.sigma = np.broadcast_to(np.asarray(sigma, float), (3,)).copy()
        self.R_ = np.diag(self.sigma ** 2)
        self.H_ = np.hstack([np.eye(3), np.zeros((3, 3))])

    def valid(self, z) -> bool:
        return bool(np.all(np.isfinite(z)))

    def dof(self, z) -> int:
        return 3

    def h(self, s, z=None):
        return s[:3].copy()

    def H(self, s, z=None):
        return self.H_

    def R(self, z=None):
        return self.R_

    # batch helpers (used for initialisation and by RecursiveGaussNewton)
    def residual_jacobian(self, X, z):
        """Whitened residual r = L^-1 (z - h) and d r/d X (for a 3-D point)."""
        return (z - X) / self.sigma, -np.diag(1 / self.sigma)


class PixelModel:
    """Pixel centre (+ optional apparent diameter) from a calibrated camera.

    An observation is z = (u, v) or z = (u, v, d); d may be NaN (size not measured).
    """

    def __init__(self, cam: Camera, sigma_px: float = 1.0, sigma_d: float | None = 1.2):
        self.cam, self.sigma_px, self.sigma_d = cam, float(sigma_px), sigma_d
        self.fD = cam.f * C.BALL_DIAMETER

    def _use_d(self, z):
        return self.sigma_d is not None and len(z) > 2 and np.isfinite(z[2]) and z[2] > 0

    def valid(self, z) -> bool:
        return bool(np.all(np.isfinite(z[:2])))

    def dof(self, z) -> int:
        return 3 if self._use_d(z) else 2

    def h(self, s, z=None):
        uv, Z = self.cam.project(s[None, :3], return_depth=True)
        if z is not None and self._use_d(z):
            return np.r_[uv[0], self.fD / Z[0]]
        return uv[0]

    def H(self, s, z=None):
        _, Jx = self.cam.project_jacobian(s[None, :3])
        H = np.zeros((self.dof(z) if z is not None else 2, 6))
        H[:2, :3] = Jx[0]
        if z is not None and self._use_d(z):
            Z = self.cam.to_camera(s[None, :3])[0, 2]
            H[2, :3] = -(self.fD / Z ** 2) * self.cam.R[2]
        return H

    def R(self, z=None):
        if z is not None and self._use_d(z):
            return np.diag([self.sigma_px ** 2] * 2 + [self.sigma_d ** 2])
        return self.sigma_px ** 2 * np.eye(2)
