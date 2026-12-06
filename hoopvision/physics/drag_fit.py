r"""Drag-aware trajectory estimation with exact ODE sensitivities.

The quadratic-drag ODE has no closed-form solution, but we can still do exact
Gauss-Newton / LM because the Jacobian of the trajectory w.r.t. its initial
state satisfies the *variational (sensitivity) equation*.

State s = (X, V) in R^6, dynamics  ds/dt = F(s) = (V, g - k |V| V).
Its Jacobian is

        A(s) = dF/ds = [[0, I], [0, M(V)]],
        M(V) = d(-k|V|V)/dV = -k ( |V| I + V V^T / |V| ) .

The state-transition matrix Phi(t) = d s(t) / d s(0) obeys
        dPhi/dt = A(s(t)) Phi ,   Phi(0) = I_6 ,
integrated alongside s with the same RK4 scheme (42-dim augmented system).
So  dX(t_i)/d theta = Phi_{1:3,:}(t_i)  and the reprojection Jacobian is
(d pi / dX) Phi_{1:3,:}, exactly as in the parabola case with A_i -> Phi_i.

Rim crossing: integrate to the step that brackets z = h on the descent,
interpolate with the cubic Hermite polynomial built from (X, V) at both ends,
and refine the root by Newton.  Implicit differentiation gives
    d tau*/d theta = -(dz/d theta) / v_z ,
    d X*/d theta   = Phi_x + V dtau/dtheta ,  d V*/d theta = Phi_v + a dtau/dtheta .
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import constants as C
from ..geometry.camera import Camera
from ..optim.lm import levenberg_marquardt
from .dynamics import distance_to_rim_circle
from .rim import Entry


def _f(X, V, k, g):
    sp = np.linalg.norm(V, axis=-1, keepdims=True)
    return V, g - k * sp * V


def _M(V, k):
    sp = np.linalg.norm(V)
    return -k * (sp * np.eye(3) + np.outer(V, V) / max(sp, 1e-12))


def integrate_sensitivity(theta, taus, k=C.DRAG_K, g=C.GRAVITY, h=2e-3):
    """Positions (n,3), velocities (n,3), and Phi (n,6,6) at times taus (relative to theta).

    Non-negative taus are integrated forward; negative taus (before the reference
    time) backward with step -h -- the ODE and its variational equation are the
    same, only the sign of dt changes.  Previously negative taus silently returned
    the state at tau = 0.
    """
    taus = np.asarray(taus, float)
    if np.any(taus < 0) or np.any(np.diff(taus) < 0):
        out_X, out_V, out_P = (np.empty((len(taus), 3)), np.empty((len(taus), 3)), np.empty((len(taus), 6, 6)))
        for sign in (1.0, -1.0):
            idx = np.flatnonzero(taus >= 0) if sign > 0 else np.flatnonzero(taus < 0)
            if not len(idx):
                continue
            order = idx[np.argsort(np.abs(taus[idx]))]
            Xs, Vs, Ps = _integrate_sensitivity_dir(theta, np.abs(taus[order]), sign, k, g, h)
            out_X[order], out_V[order], out_P[order] = Xs, Vs, Ps
        return out_X, out_V, out_P
    return _integrate_sensitivity_dir(theta, taus, 1.0, k, g, h)


def _integrate_sensitivity_dir(theta, abs_taus, sign, k, g, h):
    """RK4 of state + Phi to increasing |tau| in direction `sign` (+1 forward, -1 backward)."""
    taus = abs_taus
    X, V = np.array(theta[:3], float), np.array(theta[3:], float)
    Phi = np.eye(6)
    out_X, out_V, out_P = [], [], []
    t = 0.0

    def deriv(X, V, Phi):
        dX, dV = _f(X, V, k, g)
        A = np.zeros((6, 6))
        A[:3, 3:] = np.eye(3)
        A[3:, 3:] = _M(V, k)
        return dX, dV, A @ Phi

    for tau in taus:
        while t < tau - 1e-12:
            step = min(h, tau - t)
            dt = sign * step
            a1 = deriv(X, V, Phi)
            a2 = deriv(X + 0.5 * dt * a1[0], V + 0.5 * dt * a1[1], Phi + 0.5 * dt * a1[2])
            a3 = deriv(X + 0.5 * dt * a2[0], V + 0.5 * dt * a2[1], Phi + 0.5 * dt * a2[2])
            a4 = deriv(X + dt * a3[0], V + dt * a3[1], Phi + dt * a3[2])
            X = X + dt / 6 * (a1[0] + 2 * a2[0] + 2 * a3[0] + a4[0])
            V = V + dt / 6 * (a1[1] + 2 * a2[1] + 2 * a3[1] + a4[1])
            Phi = Phi + dt / 6 * (a1[2] + 2 * a2[2] + 2 * a3[2] + a4[2])
            t += step
        out_X.append(X.copy()); out_V.append(V.copy()); out_P.append(Phi.copy())
    return np.array(out_X), np.array(out_V), np.array(out_P)


def integrate_batch(S0: np.ndarray, t_end: float, k=C.DRAG_K, g=C.GRAVITY, h=2e-3):
    """Vectorised RK4 for many initial states S0 (N,6). Returns time grid and (T,N,6)."""
    n = int(np.ceil(t_end / h))
    X, V = S0[:, :3].copy(), S0[:, 3:].copy()
    traj = np.empty((n + 1, len(S0), 6))
    traj[0] = S0
    for i in range(n):
        k1 = _f(X, V, k, g)
        k2 = _f(X + 0.5 * h * k1[0], V + 0.5 * h * k1[1], k, g)
        k3 = _f(X + 0.5 * h * k2[0], V + 0.5 * h * k2[1], k, g)
        k4 = _f(X + h * k3[0], V + h * k3[1], k, g)
        X = X + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        V = V + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        traj[i + 1, :, :3], traj[i + 1, :, 3:] = X, V
    return np.arange(n + 1) * h, traj


def hermite_crossing(t0, t1, s0, s1, height, k=C.DRAG_K, g=C.GRAVITY):
    """Sub-step crossing time via cubic Hermite interpolation of z(t)."""
    dt = t1 - t0
    z0, z1, w0, w1 = s0[2], s1[2], s0[5], s1[5]

    def z(u):  # u in [0,1]
        h00, h10, h01, h11 = 2*u**3-3*u**2+1, u**3-2*u**2+u, -2*u**3+3*u**2, u**3-u**2
        return h00*z0 + h10*dt*w0 + h01*z1 + h11*dt*w1

    def dz(u):
        return ((6*u**2-6*u)*z0 + (3*u**2-4*u+1)*dt*w0 + (-6*u**2+6*u)*z1 + (3*u**2-2*u)*dt*w1)

    u = (z0 - height) / (z0 - z1) if z0 != z1 else 0.5
    for _ in range(8):
        d = dz(u)
        if abs(d) < 1e-15:
            break
        u = np.clip(u - (z(u) - height) / d, 0, 1)
    return t0 + u * dt


@dataclass
class DragFit:
    theta: np.ndarray
    t_ref: float
    cov: np.ndarray
    k: float
    reproj_rmse: float

    def states(self, t):
        taus = np.atleast_1d(np.asarray(t, float) - self.t_ref)
        order = np.argsort(taus)
        X, V, _ = integrate_sensitivity(self.theta, taus[order], self.k)
        Xo, Vo = np.empty_like(X), np.empty_like(V)
        Xo[order], Vo[order] = X, V
        return Xo, Vo

    def position(self, t):
        return self.states(t)[0]


def fit_drag(cam: Camera, uv, t, diam=None, theta0=None, t_ref=None, k=C.DRAG_K,
             sigma_px=1.5, sigma_d=1.5, robust=True, inliers=None) -> DragFit:
    """ML estimate of the initial state of the drag ODE (k fixed by ball physics)."""
    uv, t = np.asarray(uv, float), np.asarray(t, float)
    ok = np.all(np.isfinite(uv), axis=1) if inliers is None else inliers.copy()
    t_ref = float(t[ok][0]) if t_ref is None else t_ref
    taus = t[ok] - t_ref
    U = uv[ok]
    Dm = None if diam is None else np.asarray(diam, float)[ok]
    if theta0 is None:
        from .ballistic import fit_ballistic
        theta0 = fit_ballistic(cam, uv, t, diam, t_ref=t_ref).theta
    f = cam.f
    cache = {}

    def run(th):
        key = th.tobytes()
        if key not in cache:
            cache.clear()
            cache[key] = integrate_sensitivity(th, taus, k)
        return cache[key]

    def resid(th):
        X, _, _ = run(th)
        pred, Z = cam.project(X, return_depth=True)
        r = ((pred - U) / sigma_px).ravel()
        if Dm is not None:
            r = np.concatenate([r, (f * C.BALL_DIAMETER / Z - Dm) / sigma_d])
        return r

    def jac(th):
        X, _, Phi = run(th)
        _, Jx = cam.project_jacobian(X)
        J = np.einsum("nij,njk->nik", Jx, Phi[:, :3, :]).reshape(-1, 6) / sigma_px
        if Dm is not None:
            Z = cam.to_camera(X)[:, 2]
            Jz = np.einsum("j,njk->nk", cam.R[2], Phi[:, :3, :])
            J = np.vstack([J, -(f * C.BALL_DIAMETER / Z ** 2)[:, None] * Jz / sigma_d])
        return J

    res = levenberg_marquardt(resid, np.asarray(theta0, float), jac, max_iters=40,
                              loss="huber" if robust else "l2", loss_scale=2.0)
    m = len(res.residuals)
    chi2 = max(1.0, float(res.residuals @ res.residuals) / max(m - 6, 1))
    cov = chi2 * np.linalg.pinv(res.jacobian.T @ res.jacobian)
    X, _, _ = run(res.x)
    e = np.linalg.norm(cam.project(X) - U, axis=1)
    return DragFit(res.x, t_ref, cov, k, float(np.sqrt(np.mean(e ** 2))))


def entry_drag(theta, k=C.DRAG_K, t_max=3.0, h=2e-3, with_clearance=True) -> tuple[Entry, np.ndarray]:
    """Rim entry under drag, plus the 3x6 Jacobian of (x*, y*, angle) w.r.t. theta."""
    taus = np.arange(0, t_max, h)
    X, V, Phi = integrate_sensitivity(theta, taus, k, h=h)
    z = X[:, 2]
    apex_i = int(np.argmax(z))
    apex = float(z[apex_i])
    idx = np.flatnonzero((z[apex_i:-1] >= C.RIM_HEIGHT) & (z[apex_i + 1:] < C.RIM_HEIGHT))
    if len(idx) == 0:
        return Entry(False, apex_height=apex), np.full((3, 6), np.nan)
    i = apex_i + idx[0]
    s0, s1 = np.r_[X[i], V[i]], np.r_[X[i + 1], V[i + 1]]
    tc = hermite_crossing(taus[i], taus[i + 1], s0, s1, C.RIM_HEIGHT, k)
    Xc, Vc, Pc = integrate_sensitivity(np.r_[X[i], V[i]], [tc - taus[i]], k, h=h)
    Pc = Pc[0] @ Phi[i]  # chain the transition matrices
    P, Vv = Xc[0], Vc[0]
    sp = np.hypot(*Vv[:2])
    e = P[:2] - C.RIM_CENTER[:2]
    u = Vv[:2] / sp
    ent = Entry(True, tc, P, Vv, float(np.degrees(np.arctan2(-Vv[2], sp))), float(np.linalg.norm(Vv)),
                float(np.linalg.norm(e)), float(e @ u), float(u[0] * e[1] - u[1] * e[0]), apex)
    if with_clearance:
        lo = max(0, i - int(0.25 / h))
        ent.clearance = float(distance_to_rim_circle(X[lo:i + 40]).min() - (C.BALL_RADIUS + C.RIM_TUBE_RADIUS))
    # Jacobian by implicit differentiation
    a = C.GRAVITY - k * np.linalg.norm(Vv) * Vv
    dtau = -Pc[2] / Vv[2]
    dX = Pc[:3] + np.outer(Vv, dtau)
    dV = Pc[3:] + np.outer(a, dtau)
    A_ = -Vv[2]
    dA = -dV[2]
    dS = (Vv[0] * dV[0] + Vv[1] * dV[1]) / sp
    J = np.vstack([dX[0], dX[1], (sp * dA - A_ * dS) / (A_ ** 2 + sp ** 2)])
    return ent, J


def make_probability_drag(theta, cov, n=1000, k=C.DRAG_K, rule="disc", rng=None) -> float:
    """Monte-Carlo P(make) with a vectorised drag integrator."""
    rng = np.random.default_rng(0) if rng is None else rng
    S = rng.multivariate_normal(theta, 0.5 * (cov + cov.T), size=n, method="eigh")
    ts, traj = integrate_batch(S, 2.5, k)
    z = traj[:, :, 2]
    below = (z[:-1] >= C.RIM_HEIGHT) & (z[1:] < C.RIM_HEIGHT) & (traj[1:, :, 5] < 0)
    has = below.any(0)
    first = np.argmax(below, axis=0)
    j = np.arange(n)
    s0, s1 = traj[first, j], traj[first + 1, j]
    a = (s0[:, 2] - C.RIM_HEIGHT) / (s0[:, 2] - s1[:, 2])
    P = s0[:, :3] + a[:, None] * (s1[:, :3] - s0[:, :3])
    rho = np.hypot(P[:, 0], P[:, 1])
    if rule == "disc":
        ok = rho < C.RIM_RADIUS - C.BALL_RADIUS
    else:  # torus clearance over the descent window
        ok = rho < C.RIM_RADIUS
        win = slice(None)
        d = np.hypot(np.hypot(traj[win, :, 0], traj[win, :, 1]) - C.RIM_RADIUS, traj[win, :, 2] - C.RIM_HEIGHT)
        ok &= d.min(0) > C.BALL_RADIUS + C.RIM_TUBE_RADIUS
    return float(np.mean(has & ok))
