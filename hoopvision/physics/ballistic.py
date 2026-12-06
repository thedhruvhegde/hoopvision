r"""Metric 3-D ballistic trajectory from ONE calibrated camera.

Model.  With time t measured from a reference t_0 (seconds, known from the frame
rate) and g = (0, 0, -9.81) m/s^2,

        X(t) = p_0 + v_0 t + 1/2 g t^2 ,          theta = (p_0, v_0) in R^6 .

Why one camera suffices.  A calibrated camera turns each ball detection into a
viewing ray but leaves its depth unknown.  Scaling the whole trajectory about
the camera centre C by lambda, X' = C + lambda (X - C), keeps every point on its
ray but multiplies the acceleration by lambda.  Gravity is known in m/s^2 and
time is known from the frame rate, so lambda = 1: *gravity fixes the metric
scale*.  With 2 equations per frame and 6 unknowns the problem is generically
well posed for >= 3 frames; it becomes ill-conditioned for short arcs, where
the curvature is small compared with the pixel noise.  The Fisher information
below gives the Cramer-Rao bound for any camera placement and frame rate.
The ball's apparent diameter adds an independent (noisier) depth cue.

Linear initialisation.  With P = K[R|t] and rows p^1, p^2, p^3, the projection
x_i = (u_i, v_i) of X_i satisfies two equations that are LINEAR in X_i:

        (u_i p^3_{1:3} - p^1_{1:3}) . X_i = p^1_4 - u_i p^3_4
        (v_i p^3_{1:3} - p^2_{1:3}) . X_i = p^2_4 - v_i p^3_4 .

Since X_i = A_i theta + c_i with A_i = [I_3, t_i I_3] and c_i = 1/2 g t_i^2, each
frame contributes two linear equations in theta.  The algebraic residual equals
Z_i x (pixel error), so dividing each row pair by the current depth estimate
Z_i turns it into a pixel residual (iteratively reweighted least squares,
cf. Sturm & Triggs).

Depth from apparent size.  A sphere of diameter D at depth Z images (to first
order) as a disc of diameter d = f D / Z, so Z_i ~ f D / d_i with
first-order error propagation  sigma_Z = (f D / d^2) sigma_d = Z sigma_d / d.
The camera-frame depth is linear in theta too: Z_i = r^3 . X_i + t_3, giving one
more linear row per frame, weighted by 1/sigma_Z.

Robustness.  RANSAC over frames (minimal sample: 3 frames -> 6 equations for 6
unknowns), followed by Levenberg-Marquardt on the full maximum-likelihood
objective

    sum_i |pi(X_i(theta)) - x_i|^2 / sigma_px^2 + (d_i - f D / Z_i)^2 / sigma_d^2 ,

with the analytic Jacobian  d pi / d theta = (d pi / d X)(R)(A_i)  and
d(f D / Z) / d theta = -(f D / Z^2) r^3 A_i .  The Gauss-Newton covariance
Sigma_theta = (J^T J)^{-1} is then propagated to every derived quantity.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import constants as C
from ..geometry.camera import Camera
from ..geometry.ransac import ransac
from ..optim.lm import levenberg_marquardt


@dataclass
class BallisticFit:
    theta: np.ndarray                 # (p0, v0) at t_ref  [m, m/s]
    t_ref: float
    cov: np.ndarray                   # 6x6 covariance of theta
    inliers: np.ndarray
    reproj_rmse: float
    gravity: np.ndarray = field(default_factory=lambda: C.GRAVITY.copy())
    n_used: int = 0

    @property
    def p0(self):
        return self.theta[:3]

    @property
    def v0(self):
        return self.theta[3:]

    def position(self, t) -> np.ndarray:
        tau = np.asarray(t, float).reshape(-1, 1) - self.t_ref
        return self.p0 + self.v0 * tau + 0.5 * self.gravity * tau ** 2

    def velocity(self, t) -> np.ndarray:
        tau = np.asarray(t, float).reshape(-1, 1) - self.t_ref
        return self.v0 + self.gravity * tau

    def sample(self, n: int = 1) -> np.ndarray:
        rng = np.random.default_rng(0)
        return rng.multivariate_normal(self.theta, self.cov, size=n)


def design_block(tau: float) -> tuple[np.ndarray, np.ndarray]:
    """X(tau) = A theta + c  with A = [I, tau I], c = 1/2 g tau^2."""
    A = np.hstack([np.eye(3), tau * np.eye(3)])
    return A, 0.5 * C.GRAVITY * tau ** 2


def _linear_system(cam: Camera, uv, taus, diam, sigma_px, sigma_d, depth_guess, use_size, gravity):
    P = cam.P
    rows, rhs = [], []
    f = cam.f
    for k, ((u, v), tau) in enumerate(zip(uv, taus)):
        A = np.hstack([np.eye(3), tau * np.eye(3)])
        c = 0.5 * gravity * tau ** 2
        Z = depth_guess[k]
        for coord, prow in ((u, P[0]), (v, P[1])):
            a = coord * P[2, :3] - prow[:3]
            b = prow[3] - coord * P[2, 3]
            w = 1.0 / (Z * sigma_px)
            rows.append(w * (a @ A))
            rhs.append(w * (b - a @ c))
        if use_size and diam is not None and np.isfinite(diam[k]) and diam[k] > 0:
            Zm = f * C.BALL_DIAMETER / diam[k]
            sZ = Zm * sigma_d / diam[k]
            r3 = cam.R[2]
            rows.append((r3 @ A) / sZ)
            rhs.append((Zm - cam.t[2] - r3 @ c) / sZ)
    return np.asarray(rows), np.asarray(rhs)


def fit_linear(cam: Camera, uv, t, diam=None, t_ref=None, sigma_px=1.0, sigma_d=1.0,
               use_size=True, gravity=C.GRAVITY, irls_iters=3) -> np.ndarray:
    """Weighted linear least squares for theta (with IRLS depth reweighting)."""
    uv, t = np.asarray(uv, float), np.asarray(t, float)
    t_ref = t[0] if t_ref is None else t_ref
    taus = t - t_ref
    if diam is not None and use_size:
        depth = cam.f * C.BALL_DIAMETER / np.where(np.asarray(diam) > 0, diam, np.nan)
        depth = np.where(np.isfinite(depth), depth, np.nanmedian(depth))
    else:
        depth = np.full(len(t), np.linalg.norm(cam.center - C.RIM_CENTER))
    theta = None
    for _ in range(irls_iters):
        A, b = _linear_system(cam, uv, taus, diam, sigma_px, sigma_d, depth, use_size, gravity)
        theta = np.linalg.lstsq(A, b, rcond=None)[0]
        X = theta[:3] + np.outer(taus, theta[3:]) + 0.5 * np.outer(taus ** 2, gravity)
        Z = cam.to_camera(X)[:, 2]
        if np.all(Z > 0.1):
            depth = Z
    return theta


def predicted_observations(cam: Camera, theta, taus, gravity=C.GRAVITY):
    X = theta[:3] + np.outer(taus, theta[3:]) + 0.5 * np.outer(taus ** 2, gravity)
    uv, Z = cam.project(X, return_depth=True)
    return uv, cam.f * C.BALL_DIAMETER / Z, X


def reprojection_errors(cam, theta, uv, taus, gravity=C.GRAVITY) -> np.ndarray:
    pred, _, _ = predicted_observations(cam, theta, taus, gravity)
    return np.linalg.norm(pred - uv, axis=1)


def fit_ballistic(cam: Camera, uv, t, diam=None, *, t_ref=None, sigma_px=1.5, sigma_d=1.5,
                  use_size=True, robust=True, ransac_threshold=6.0, rng=None,
                  gravity=C.GRAVITY) -> BallisticFit:
    """Full estimator: RANSAC(linear) -> LM on the ML objective -> covariance."""
    uv, t = np.asarray(uv, float), np.asarray(t, float)
    ok = np.all(np.isfinite(uv), axis=1)
    if diam is not None:
        diam = np.asarray(diam, float)
    uv_o, t_o = uv[ok], t[ok]
    d_o = diam[ok] if diam is not None else None
    if len(t_o) < 3:
        raise ValueError("need >= 3 valid detections")
    t_ref = float(t_o[0]) if t_ref is None else t_ref
    taus = t_o - t_ref

    if robust and len(t_o) >= 6:
        def fit_idx(idx):
            try:
                return fit_linear(cam, uv_o[idx], t_o[idx], None if d_o is None else d_o[idx],
                                  t_ref, sigma_px, sigma_d, use_size, gravity, irls_iters=2)
            except np.linalg.LinAlgError:
                return None

        def degenerate(idx):  # frames too close in time give an ill-posed velocity
            return np.ptp(taus[idx]) < 0.05

        rr = ransac(len(t_o), 3, fit_idx, lambda th: reprojection_errors(cam, th, uv_o, taus, gravity),
                    ransac_threshold, max_iters=500, rng=rng, degenerate=degenerate)
        inl = rr.inliers
    else:
        inl = np.ones(len(t_o), bool)
    theta0 = fit_linear(cam, uv_o[inl], t_o[inl], None if d_o is None else d_o[inl],
                        t_ref, sigma_px, sigma_d, use_size, gravity)

    # ---------------------------------------------- maximum-likelihood refinement
    U, T_ = uv_o[inl], taus[inl]
    Dm = d_o[inl] if (d_o is not None and use_size) else None
    size_ok = None if Dm is None else (np.isfinite(Dm) & (Dm > 0))
    f = cam.f

    def resid(th):
        pred, dpred, _ = predicted_observations(cam, th, T_, gravity)
        r = ((pred - U) / sigma_px).ravel()
        if Dm is not None:
            r = np.concatenate([r, (dpred[size_ok] - Dm[size_ok]) / sigma_d])
        return r

    def jac(th):
        X = th[:3] + np.outer(T_, th[3:]) + 0.5 * np.outer(T_ ** 2, gravity)
        _, Jx = cam.project_jacobian(X)                     # (n,2,3)
        n = len(T_)
        JA = np.zeros((n, 2, 6))
        JA[:, :, :3] = Jx
        JA[:, :, 3:] = Jx * T_[:, None, None]
        J = JA.reshape(-1, 6) / sigma_px
        if Dm is not None:
            Z = cam.to_camera(X)[:, 2]
            r3 = cam.R[2]
            Jd = -(f * C.BALL_DIAMETER / Z ** 2)[:, None] * np.hstack([np.tile(r3, (n, 1)), T_[:, None] * r3])
            J = np.vstack([J, Jd[size_ok] / sigma_d])
        return J

    res = levenberg_marquardt(resid, theta0, jac, max_iters=50,
                              loss="huber" if robust else "l2", loss_scale=2.0)
    theta = res.x
    # Covariance from the noise model (residuals are already whitened -> sigma^2 = 1),
    # inflated by the reduced chi-square when the model under-fits (e.g. drag).
    m, n6 = res.jacobian.shape
    chi2_red = max(1.0, float(res.residuals @ res.residuals) / max(m - n6, 1))
    cov = chi2_red * np.linalg.pinv(res.jacobian.T @ res.jacobian)
    e = reprojection_errors(cam, theta, uv_o, taus, gravity)
    inliers_full = np.zeros(len(t), bool)
    inliers_full[np.flatnonzero(ok)[inl]] = True
    return BallisticFit(theta, t_ref, cov, inliers_full, float(np.sqrt(np.mean(e[inl] ** 2))),
                        gravity.copy(), int(inl.sum()))


# ------------------------------------------------------------------ ablations
def fit_free_acceleration(cam: Camera, uv, t, diam=None, sigma_px=1.5, sigma_d=1.5):
    """Ablation: same estimator but the acceleration a is a free 3-vector
    (9 unknowns: X = p0 + v0 tau + 1/2 a tau^2).  With a perfectly calibrated
    camera the estimate of |a| is itself a self-check of metric scale."""
    uv, t = np.asarray(uv, float), np.asarray(t, float)
    taus = t - t[0]
    P = cam.P
    rows, rhs = [], []
    depth = (cam.f * C.BALL_DIAMETER / np.asarray(diam)) if diam is not None else \
        np.full(len(t), np.linalg.norm(cam.center - C.RIM_CENTER))
    for k, ((u, v), tau) in enumerate(zip(uv, taus)):
        A = np.hstack([np.eye(3), tau * np.eye(3), 0.5 * tau ** 2 * np.eye(3)])
        for coord, prow in ((u, P[0]), (v, P[1])):
            a = coord * P[2, :3] - prow[:3]
            w = 1.0 / (depth[k] * sigma_px)
            rows.append(w * (a @ A))
            rhs.append(w * (prow[3] - coord * P[2, 3]))
        if diam is not None:
            sZ = depth[k] * sigma_d / diam[k]
            rows.append((cam.R[2] @ A) / sZ)
            rhs.append((depth[k] - cam.t[2]) / sZ)
    th = np.linalg.lstsq(np.asarray(rows), np.asarray(rhs), rcond=None)[0]
    return th[:3], th[3:6], th[6:9]


def backproject_by_size(cam: Camera, uv, diam) -> np.ndarray:
    """Ablation 'no gravity prior': per-frame 3-D points from Z = f D / d alone."""
    Z = cam.f * C.BALL_DIAMETER / np.asarray(diam, float)
    return cam.backproject_depth(uv, Z)


def fisher_information(cam: Camera, t, theta, sigma_px=1.0, sigma_d=None):
    """Fisher information J^T J / sigma^2 for a hypothetical observation schedule:
    use to compute Cramer-Rao lower bounds on theta (and on entry angle via the
    delta method) as a function of camera placement and frame rate."""
    taus = np.asarray(t, float) - t[0]
    X = theta[:3] + np.outer(taus, theta[3:]) + 0.5 * np.outer(taus ** 2, C.GRAVITY)
    _, Jx = cam.project_jacobian(X)
    J = np.concatenate([Jx, Jx * taus[:, None, None]], axis=2).reshape(-1, 6) / sigma_px
    if sigma_d is not None:
        Z = cam.to_camera(X)[:, 2]
        r3 = cam.R[2]
        Jd = -(cam.f * C.BALL_DIAMETER / Z ** 2)[:, None] * np.hstack([np.tile(r3, (len(taus), 1)), taus[:, None] * r3])
        J = np.vstack([J, Jd / sigma_d])
    return J.T @ J
