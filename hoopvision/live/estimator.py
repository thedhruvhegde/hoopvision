r"""Recursive estimators of the ball state under the drag ODE.

Two estimators share the process model of ``dynamics`` and the measurement
models of ``models``.

1. Extended Kalman filter (``DragEKF``) -- O(1) per observation
-----------------------------------------------------------------
State s_k = (X, V)(t_k).  Discrete model

    s_{k+1} = phi_{dt}(s_k) + w_k ,   w_k ~ N(0, Q(dt)) ,      (RK4 drag flow)
    z_k     = h(s_k) + n_k ,          n_k ~ N(0, R_k) .

Predict:   s^- = phi_dt(s^+),   P^- = F P^+ F^T + Q,   F = Phi(dt) (variational eq.)
Update:    nu = z - h(s^-),  H = dh/ds(s^-),  S = H P^- H^T + R,
           K = P^- H^T S^-1,  s^+ = s^- + K nu,
           P^+ = (I - K H) P^- (I - K H)^T + K R K^T     (Joseph form).

Gating: under a consistent filter NIS = nu^T S^-1 nu ~ chi^2(m); observations
with NIS > chi^2_m(1 - alpha) are rejected as outliers (the state is only
predicted).  The time-average of NIS is the consistency test used to tune q.

Iterated update (optional, ``iterations > 1``) for the pixel model: the update
is the Gauss-Newton solution of the MAP problem
    min_s |s - s^-|^2_{P^-^-1} + |z - h(s)|^2_{R^-1},
iterated as  s_{i+1} = s^- + K_i (z - h(s_i) - H_i (s^- - s_i)),  K_i with H_i = H(s_i)
(Bell & Cathey 1993).  One iteration is the ordinary EKF.

Why the EKF reproduces the batch fit.  With Q = 0 the dynamics are a
deterministic, invertible flow, s_k = phi_{t_k - t_0}(theta), so every past
measurement is a measurement of the initial state theta.  In information form
the update reads  P_k^{-1} = P_{k-1|k}^{-1} + H_k^T R^-1 H_k  and, mapped back to
theta with Phi_k = d s_k / d theta,

    Phi_k^T P_k^{-1} Phi_k = Lambda_0 + sum_{i<=k} Phi_i^T H_i^T R^-1 H_i Phi_i = J^T R^-1 J ,

which is exactly the Gauss-Newton normal matrix of the batch problem
min_theta sum_i |z_i - h(phi_{t_i}(theta))|^2_{R^-1}.  For a linear-Gaussian
model the two are identical; here the only difference is that the EKF
linearises each H_i Phi_i once, at the filtered estimate available at time
t_i, instead of at the final estimate.  The drag ODE is weakly nonlinear (drag
~14% of g) and the 3-D measurement model is linear, so the difference is far
below the noise level (tests/test_live.py checks this).

Initialisation.  The first ``n_init`` valid observations are fitted in batch
(gravity-fixed linear least squares -> Gauss-Newton on the drag model, state
parametrised at the LAST of these times so that no forward propagation is
needed).  The filter starts from that MAP estimate and its Laplace covariance
(J^T R^-1 J)^-1: this is the posterior of the first n_init observations under
a flat prior, i.e. the exact Bayesian initialisation for Q = 0.  Observations
whose whitened residual exceeds the chi^2 gate are dropped from the buffer and
the filter waits for more data.

2. Recursive Gauss-Newton (``RecursiveGaussNewton``) -- O(n) per observation
---------------------------------------------------------------------------
Keeps all accepted observations, parametrises the trajectory by the state at
the latest observation time, warm-starts from the propagated previous
estimate and performs a few Gauss-Newton iterations on the full batch
objective after every observation (information accumulation J^T J with
relinearisation).  With Q = 0 it is the batch MAP estimator evaluated
causally; it serves as the reference that the EKF should match and as a
slower but linearisation-error-free alternative.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from .. import constants as C
from ..physics.ballistic import fit_linear
from .dynamics import flow, process_noise, rk4_step
from .models import PixelModel, Point3DModel


# ------------------------------------------------------------------ batch helpers
def trajectory_jacobians(s_ref: np.ndarray, t_ref: float, ts: np.ndarray, k: float = C.DRAG_K,
                         h_max: float = 1 / 50):
    """States s(t_i) and Phi_i = d s(t_i) / d s(t_ref) for times ts (any order).

    Integrates once through the sorted times (backwards and/or forwards from t_ref),
    chaining the per-interval transition matrices:  Phi(t_i) = Phi(t_i, t_j) Phi(t_j).
    """
    ts = np.asarray(ts, float)
    S = np.empty((len(ts), 6))
    Ph = np.empty((len(ts), 6, 6))
    for direction in (-1, 1):
        idx = np.flatnonzero(ts <= t_ref) if direction < 0 else np.flatnonzero(ts > t_ref)
        # backward: descending times; forward: ascending times
        idx = idx[np.argsort(ts[idx])[::-1]] if direction < 0 else idx[np.argsort(ts[idx])]
        s, Phi, t = np.asarray(s_ref, float).copy(), np.eye(6), t_ref
        for i in idx:
            dt = ts[i] - t
            if dt != 0:
                n = max(1, int(np.ceil(abs(dt) / h_max)))
                for _ in range(n):
                    s, Phi = rk4_step(s, Phi, dt / n, k)
            t = ts[i]
            S[i], Ph[i] = s, Phi
    return S, Ph


def _whiten(model, s, z):
    """Whitened residual and Jacobian w.r.t. s of one observation."""
    zz = z if model.dof(z) == len(z) else z[:model.dof(z)]
    Lr = 1.0 / np.sqrt(np.diag(model.R(z)))
    return Lr * (zz - model.h(s, z)), -(Lr[:, None] * model.H(s, z))


def gauss_newton_batch(model, ts, zs, s0, t_ref, k=C.DRAG_K, iters=10, prior=None, tol=1e-9, max_step=5.0):
    """MAP state at t_ref:  min sum_i |z_i - h(phi(s; t_i - t_ref))|^2_R  (+ optional Gaussian prior).

    Returns (s, P, whitened residual blocks list)."""
    s = np.asarray(s0, float).copy()

    def build(s):
        Ss, Ph = trajectory_jacobians(s, t_ref, ts, k)
        r, J = [], []
        for i, z in enumerate(zs):
            ri, Ji = _whiten(model, Ss[i], z)
            r.append(ri)
            J.append(Ji @ Ph[i])
        if prior is not None:
            m, Pinv_sqrt = prior
            r.append(Pinv_sqrt @ (m - s))
            J.append(-Pinv_sqrt)  # d r / d s
        return r, J

    r, J = build(s)
    cost = sum(float(x @ x) for x in r)
    for _ in range(iters):
        Jm, rv = np.vstack(J), np.concatenate(r)
        Hm = Jm.T @ Jm
        g = Jm.T @ rv
        mu = 1e-9 * np.trace(Hm) / 6
        try:
            step = -np.linalg.solve(Hm + mu * np.eye(6), g)
        except np.linalg.LinAlgError:
            break
        nrm = np.linalg.norm(step)
        if not np.isfinite(nrm):
            break
        if nrm > max_step:          # crude trust region: a shot state never moves by > max_step per iteration
            step *= max_step / nrm
        lam = 1.0
        while lam > 1e-4:
            r_n, J_n = build(s + lam * step)
            c_n = sum(float(x @ x) for x in r_n)
            if np.isfinite(c_n) and c_n <= cost:
                break
            lam *= 0.5
        else:
            break
        s, r, J, dc = s + lam * step, r_n, J_n, cost - c_n
        cost = c_n
        if dc < tol * max(cost, 1.0) or np.linalg.norm(lam * step) < 1e-10:
            break
    Jm = np.vstack(J)
    P = np.linalg.pinv(Jm.T @ Jm)
    return s, 0.5 * (P + P.T), r


def initial_guess(model, ts, zs, t_ref):
    """Gravity-fixed (drag-free) linear least squares for the state at t_ref."""
    ts = np.asarray(ts, float)
    tau = ts - t_ref
    if isinstance(model, Point3DModel):
        Z = np.asarray(zs, float)
        A = np.column_stack([np.ones_like(tau), tau])
        Y = Z.copy()
        Y[:, 2] += 0.5 * C.G * tau ** 2
        coef = np.linalg.lstsq(A, Y, rcond=None)[0]
        return np.r_[coef[0], coef[1]]
    uv = np.array([z[:2] for z in zs])
    d = np.array([z[2] if len(z) > 2 else np.nan for z in zs])
    use = model.sigma_d is not None and np.isfinite(d).sum() >= 2
    return fit_linear(model.cam, uv, ts, d if use else None, t_ref=t_ref, sigma_px=model.sigma_px,
                      sigma_d=model.sigma_d or 1.0, use_size=use)


# ------------------------------------------------------------------------ EKF
class DragEKF:
    def __init__(self, model, q: float | np.ndarray = 0.05, k: float = C.DRAG_K, n_init: int = 3,
                 gate_prob: float = 0.999, iterations: int = 1, max_rejects: int = 6):
        self.model, self.q, self.k = model, q, k
        self.n_init, self.gate_prob, self.iterations = n_init, gate_prob, iterations
        self.max_rejects = max_rejects
        self.reset()

    def reset(self):
        self.s = self.P = None
        self.t = None
        self.buf_t, self.buf_z = [], []
        self.n_updates = 0
        self.rejects = 0
        self.last_nis = np.nan
        self.last_dof = 0

    @property
    def initialised(self) -> bool:
        return self.s is not None

    def gate(self, dof: int) -> float:
        return float(stats.chi2.ppf(self.gate_prob, dof))

    # -------------------------------------------------------------- init
    def _try_initialise(self):
        ts, zs = np.asarray(self.buf_t), list(self.buf_z)
        t_ref = ts[-1]
        try:
            s0 = initial_guess(self.model, ts, zs, t_ref)
            s, P, r = gauss_newton_batch(self.model, ts, zs, s0, t_ref, self.k)
        except (np.linalg.LinAlgError, ValueError):
            self.buf_t.pop(0); self.buf_z.pop(0)
            return False
        e2 = np.array([float(x @ x) for x in r])
        lim = np.array([self.gate(len(x)) for x in r])
        if not np.all(np.isfinite(e2)) or not np.all(np.isfinite(s)):
            self.buf_t.pop(0); self.buf_z.pop(0)
            return False
        if np.any(e2 > lim):
            j = int(np.argmax(e2 / lim))
            self.buf_t.pop(j); self.buf_z.pop(j)
            return False
        if not self._plausible(s) or not np.all(np.isfinite(P)):
            self.buf_t.pop(0); self.buf_z.pop(0)
            return False
        self.s, self.P, self.t = s, P, t_ref
        self.n_updates = len(ts)
        return True

    def _plausible(self, s) -> bool:
        """Finite, in front of the camera (pixel model), and not absurdly fast (|V| < 30 m/s)."""
        if not np.all(np.isfinite(s)) or np.linalg.norm(s[3:]) > 30.0:
            return False
        if isinstance(self.model, PixelModel):
            return bool(self.model.cam.to_camera(s[None, :3])[0, 2] > 0.1)
        return True

    # ---------------------------------------------------------- predict
    def predict(self, t: float):
        dt = t - self.t
        if dt < 0:
            raise ValueError("observations must arrive in time order")
        if dt > 0:
            self.s, F = flow(self.s, dt, self.k)
            self.P = F @ self.P @ F.T + process_noise(dt, self.q)
            self.t = t
        return self.s, self.P

    # ----------------------------------------------------------- update
    def update(self, z) -> tuple[bool, float]:
        m = self.model
        s_pr, P_pr = self.s, self.P
        R = m.R(z)
        zz = np.asarray(z, float)[:m.dof(z)]
        H = m.H(s_pr, z)
        nu = zz - m.h(s_pr, z)
        S = H @ P_pr @ H.T + R
        Si = np.linalg.inv(S)
        nis = float(nu @ Si @ nu)
        if nis > self.gate(len(zz)):
            return False, nis
        s_i = s_pr
        for it in range(self.iterations):
            H = m.H(s_i, z)
            S = H @ P_pr @ H.T + R
            K = P_pr @ H.T @ np.linalg.inv(S)
            s_n = s_pr + K @ (zz - m.h(s_i, z) - H @ (s_pr - s_i))
            if not self._plausible(s_n):
                if it == 0:
                    return False, nis
                H = m.H(s_i, z)   # keep the previous iterate
                K = P_pr @ H.T @ np.linalg.inv(H @ P_pr @ H.T + R)
                break
            s_i = s_n
        IKH = np.eye(6) - K @ H
        self.s = s_i
        self.P = IKH @ P_pr @ IKH.T + K @ R @ K.T
        return True, nis

    # ---------------------------------------------------- streaming API
    def step(self, t: float, z) -> str:
        """Ingest one (time-stamped) observation; returns a status string."""
        z = np.asarray(z, float)
        self.last_nis, self.last_dof = np.nan, 0
        if not self.initialised:
            if self.model.valid(z):
                self.buf_t.append(float(t)); self.buf_z.append(z)
                if len(self.buf_t) >= self.n_init and self._try_initialise():
                    return "init"
            return "buffer"
        self.predict(t)
        if not self.model.valid(z):
            return "missing"
        ok, nis = self.update(z)
        self.last_nis, self.last_dof = nis, self.model.dof(z)
        if ok and not (self._plausible(self.s) and np.all(np.isfinite(self.P))):   # diverged: restart
            self.reset()
            return "rejected"
        if ok:
            self.rejects = 0
            self.n_updates += 1
            return "update"
        self.rejects += 1
        if self.rejects >= self.max_rejects:   # lost track: restart from this observation
            self.reset()
            self.buf_t.append(float(t)); self.buf_z.append(z)
        return "rejected"


# ------------------------------------------------------- recursive Gauss-Newton
class RecursiveGaussNewton(DragEKF):
    """Causal batch MAP: relinearise all accepted observations after every new one."""

    def __init__(self, model, k: float = C.DRAG_K, n_init: int = 3, gate_prob: float = 0.999,
                 gn_iters: int = 2, **kw):
        super().__init__(model, q=0.0, k=k, n_init=n_init, gate_prob=gate_prob, **kw)
        self.gn_iters = gn_iters

    def _try_initialise(self):
        ok = super()._try_initialise()
        if ok:
            self.obs_t, self.obs_z = list(self.buf_t), list(self.buf_z)
        return ok

    def update(self, z):
        m = self.model
        zz = np.asarray(z, float)[:m.dof(z)]
        H = m.H(self.s, z)
        nu = zz - m.h(self.s, z)
        S = H @ self.P @ H.T + m.R(z)
        nis = float(nu @ np.linalg.solve(S, nu))
        if nis > self.gate(len(zz)):
            return False, nis
        self.obs_t.append(self.t); self.obs_z.append(z)
        self.s, self.P, _ = gauss_newton_batch(m, np.asarray(self.obs_t), self.obs_z, self.s, self.t,
                                               self.k, iters=self.gn_iters)
        return True, nis
