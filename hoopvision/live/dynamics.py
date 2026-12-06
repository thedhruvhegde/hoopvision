r"""Process model of the live filter: drag ODE flow, transition matrix, noise.

State.  s = (X, V) in R^6 (ball centre [m] and velocity [m/s], world frame),
dynamics

        ds/dt = F(s) = ( V ,  g - k |V| V ) ,       k = rho C_d A / (2 m) .

Flow and transition matrix.  Let phi_dt(s) be the solution after dt.  Its
Jacobian, the state-transition matrix Phi(dt) = d phi_dt(s) / d s, solves the
variational equation

        dPhi/dt = A(s(t)) Phi ,  Phi(0) = I ,
        A(s) = [[0, I], [0, M(V)]] ,  M(V) = -k ( |V| I + V V^T / |V| ) .

Because A has a zero first block-row except for I, the product A Phi only
needs the velocity rows Phi_v = Phi[3:]:   A Phi = [ Phi_v ; M(V) Phi_v ].
We integrate (s, Phi) jointly with classical RK4.  The drag time constant is
1/(k|V|) ~ 6 s, so the solution is extremely smooth: RK4 with h = 1/60 s has a
local error O(h^5 k^2 |V| g) ~ 1e-9 m, i.e. one RK4 step per video frame is
"exact" for all practical purposes (checked against the 2 ms reference
integrator of physics/drag_fit.py in tests/test_live.py).  Note that the RK4
update of Phi is itself the exact Jacobian of the RK4 map (RK4 is linear in
its stages and the stage Jacobians are A evaluated at the stage states), so the
EKF linearisation is consistent with the discrete process model.

Process noise.  Unmodelled forces (spin/Magnus, the uncertain drag
coefficient, tracker jitter that is correlated in time) are modelled as a
continuous white acceleration w(t) with power spectral density q [m^2/s^3]:
ds = F(s) dt + G dW, G = [0; I].  To first order (ignoring the O(k|V| dt)
drag terms in the noise integral)

        Q(dt) = int_0^dt Phi(u) G q G^T Phi(u)^T du
              ~ q [[dt^3/3 I, dt^2/2 I], [dt^2/2 I, dt I]] ,

the classical "white-noise acceleration" (discrete Wiener) model.

Rim crossing and its Jacobian.  From the current state s_k we integrate (s,
Phi) forward with step h until the descending bracket z(t_i) >= h_rim > z(t_{i+1}),
solve z(tau*) = h_rim on the bracket with the cubic Hermite interpolant (exact
to O(h^4)) refined by Newton, and take one RK4 step of length tau* - t_i to get
s* and Phi* = Phi(tau*) Phi(t_i) (chain rule for flows).  Implicit
differentiation of z(tau*(s), s) = h_rim gives

        d tau*/d s = -Phi*_{z,:} / v*_z ,
        d X*/d s   = Phi*_{X,:} + v* (d tau*/d s) ,
        d V*/d s   = Phi*_{V,:} + a* (d tau*/d s) ,   a* = g - k|v*|v* ,

and the entry angle alpha = atan2(-v_z, |v_xy|) has gradient
(|v_xy| d(-v_z) - (-v_z) d|v_xy|) / (v_z^2 + |v_xy|^2).  The 4x6 Jacobian J of
(x*, y*, alpha, tau*) maps the filter covariance P to the predicted entry
covariance  S = J P J^T  (delta method), which is what the physics P(make)
integrates over.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import constants as C
from ..physics.drag_fit import hermite_crossing

_G = C.GRAVITY
_I3 = np.eye(3)


def _deriv(X, V, Pv, k):
    """Right-hand side of the augmented system; Pv = velocity rows of Phi (3x6)."""
    sp = np.sqrt(V @ V)
    dV = _G - k * sp * V
    M = -k * (sp * _I3 + np.outer(V, V) / max(sp, 1e-12))
    return V, dV, Pv, M @ Pv          # dX, dV, dPhi_x = Phi_v, dPhi_v = M Phi_v


def rk4_step(s: np.ndarray, Phi: np.ndarray | None, dt: float, k: float = C.DRAG_K):
    """One RK4 step of (s, Phi).  If Phi is None only the state is integrated."""
    X, V = s[:3], s[3:]
    if Phi is None:
        def fv(v):
            return _G - k * np.sqrt(v @ v) * v
        k1x, k1v = V, fv(V)
        k2x, k2v = V + 0.5 * dt * k1v, fv(V + 0.5 * dt * k1v)
        k3x, k3v = V + 0.5 * dt * k2v, fv(V + 0.5 * dt * k2v)
        k4x, k4v = V + dt * k3v, fv(V + dt * k3v)
        return np.r_[X + dt / 6 * (k1x + 2 * k2x + 2 * k3x + k4x),
                     V + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)], None
    Px, Pv = Phi[:3], Phi[3:]
    a1 = _deriv(X, V, Pv, k)
    a2 = _deriv(X + 0.5 * dt * a1[0], V + 0.5 * dt * a1[1], Pv + 0.5 * dt * a1[3], k)
    a3 = _deriv(X + 0.5 * dt * a2[0], V + 0.5 * dt * a2[1], Pv + 0.5 * dt * a2[3], k)
    a4 = _deriv(X + dt * a3[0], V + dt * a3[1], Pv + dt * a3[3], k)
    w = dt / 6
    Xn = X + w * (a1[0] + 2 * a2[0] + 2 * a3[0] + a4[0])
    Vn = V + w * (a1[1] + 2 * a2[1] + 2 * a3[1] + a4[1])
    Pxn = Px + w * (a1[2] + 2 * a2[2] + 2 * a3[2] + a4[2])
    Pvn = Pv + w * (a1[3] + 2 * a2[3] + 2 * a3[3] + a4[3])
    return np.r_[Xn, Vn], np.vstack([Pxn, Pvn])


def flow(s: np.ndarray, dt: float, k: float = C.DRAG_K, h_max: float = 1 / 50,
         with_phi: bool = True):
    """phi_dt(s) and Phi(dt) (dt may be negative: the flow is integrated backwards)."""
    s = np.asarray(s, float)
    Phi = np.eye(6) if with_phi else None
    if dt == 0:
        return s.copy(), Phi
    n = max(1, int(np.ceil(abs(dt) / h_max)))
    h = dt / n
    for _ in range(n):
        s, Phi = rk4_step(s, Phi, h, k)
    return s, Phi


def process_noise(dt: float, q: float | np.ndarray) -> np.ndarray:
    """Discrete white-noise-acceleration covariance Q(dt) (q scalar or per-axis 3-vector)."""
    qv = np.broadcast_to(np.asarray(q, float), (3,))
    dt = abs(dt)
    Q = np.zeros((6, 6))
    i = np.arange(3)
    Q[i, i] = qv * dt ** 3 / 3
    Q[i, i + 3] = Q[i + 3, i] = qv * dt ** 2 / 2
    Q[i + 3, i + 3] = qv * dt
    return Q


@dataclass
class RimPrediction:
    """Predicted rim-plane crossing from the current state (all metres / s / rad)."""
    reaches: bool
    ttr: float = np.nan              # time from the current state to the crossing [s]
    point: np.ndarray | None = None  # X* (3,)
    velocity: np.ndarray | None = None
    angle: float = np.nan            # entry angle [rad]
    depth: float = np.nan            # e . u   (+ long)
    lateral: float = np.nan          # u x e   (+ left)
    J: np.ndarray | None = None      # (4,6) d(x*, y*, alpha, tau*)/ds
    S: np.ndarray | None = None      # (4,4) covariance of (x*, y*, alpha, tau*)
    apex: float = np.nan
    passed: bool = False             # the ball is already below the rim plane, descending

    @property
    def entry_sd(self) -> float:
        return float(np.sqrt(self.S[0, 0] + self.S[1, 1])) if self.S is not None else np.nan

    @property
    def u(self) -> np.ndarray:
        v = self.velocity[:2]
        return v / max(np.linalg.norm(v), 1e-12)


def rim_entry_prediction(s: np.ndarray, P: np.ndarray | None = None, k: float = C.DRAG_K,
                         h: float = 1 / 25, t_max: float = 2.5, t_back: float = 0.25,
                         rim_center: np.ndarray = C.RIM_CENTER) -> RimPrediction:
    """Propagate the state to the descending rim-plane crossing (see module docstring).

    If the state is already below the rim plane and descending (the estimate has just
    crossed it -- this happens in the last frames before the rim), the flow is integrated
    BACKWARDS (at most t_back) to the crossing that just happened; then ttr <= 0 and
    ``passed`` is True.  The Jacobian formulas are unchanged (Phi of a backward flow)."""
    hr = rim_center[2]
    s = np.asarray(s, float)
    if not np.all(np.isfinite(s)):
        return RimPrediction(False)
    apex = s[2]
    passed = bool(s[2] < hr and s[5] <= 0)
    if passed:
        Phi, t, cur = np.eye(6), 0.0, s
        while t > -t_back:
            prev, Phi_prev = rk4_step(cur, Phi, -h, k)          # state h earlier, d prev / d s
            if prev[2] >= hr:
                tc = hermite_crossing(0.0, h, prev, cur, hr, k)  # offset from the earlier state
                sc, Pc = rk4_step(prev, np.eye(6), tc, k)
                Pc = Pc @ Phi_prev
                tau = t - h + tc
                apex = max(apex, prev[2])
                break
            cur, Phi, t = prev, Phi_prev, t - h
        else:
            return RimPrediction(False, passed=True, apex=float(s[2]))
    else:
        Phi = np.eye(6)
        t = 0.0
        while t < t_max:
            s1, Phi1 = rk4_step(s, Phi, h, k)
            apex = max(apex, s1[2])
            if s[2] >= hr > s1[2] and s1[5] < 0:
                tc = hermite_crossing(0.0, h, s, s1, hr, k)
                sc, Pc = rk4_step(s, np.eye(6), tc, k)
                Pc = Pc @ Phi
                tau = t + tc
                break
            if s1[5] < 0 and s1[2] < hr:   # descending below the rim without a bracket: apex below the rim
                return RimPrediction(False, apex=float(apex))
            s, Phi, t = s1, Phi1, t + h
        else:
            return RimPrediction(False, apex=float(apex))
    Xc, Vc = sc[:3], sc[3:]
    a = _G - k * np.linalg.norm(Vc) * Vc
    dtau = -Pc[2] / Vc[2]
    dX = Pc[:3] + np.outer(Vc, dtau)
    dV = Pc[3:] + np.outer(a, dtau)
    sp = np.hypot(Vc[0], Vc[1])
    A_ = -Vc[2]
    dS = (Vc[0] * dV[0] + Vc[1] * dV[1]) / sp
    dA = -dV[2]
    J = np.vstack([dX[0], dX[1], (sp * dA - A_ * dS) / (A_ ** 2 + sp ** 2), dtau])
    e = Xc[:2] - rim_center[:2]
    u = Vc[:2] / sp
    pred = RimPrediction(True, float(tau), Xc, Vc, float(np.arctan2(A_, sp)), float(e @ u),
                         float(u[0] * e[1] - u[1] * e[0]), J, None, float(apex), passed)
    if P is not None:
        pred.S = J @ P @ J.T
    return pred
