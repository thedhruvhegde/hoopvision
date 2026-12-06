r"""Constant-acceleration Kalman filter + RTS smoother for the 2-D ball track.

State  s = (u, v, u', v', u'', v'')  (pixels, px/s, px/s^2).  Per axis,

    F = [[1, dt, dt^2/2], [0, 1, dt], [0, 0, 1]] ,

and the process noise comes from a continuous white-noise *jerk* of spectral
density q (the "Wiener-process acceleration" model, Bar-Shalom et al. 2001):

    Q = q [[dt^5/20, dt^4/8, dt^3/6],
           [dt^4/8,  dt^3/3, dt^2/2],
           [dt^3/6,  dt^2/2, dt    ]] ,

obtained from  Q = int_0^dt F(s) G G^T F(s)^T ds  with G = (0, 0, 1)^T.

Why acceleration in the IMAGE plane is (nearly) constant: in 3-D the ball has
constant acceleration g; perspective division makes the image acceleration
vary slowly with depth, an effect q absorbs.

Measurement z = (u, v) + noise (R = sigma^2 I).  Update in Joseph form
    P+ = (I - K H) P (I - K H)^T + K R K^T
which stays symmetric positive semi-definite in finite precision.

Gating.  The innovation nu = z - H s has covariance S = H P H^T + R; under the
correct model the squared Mahalanobis distance  d^2 = nu^T S^{-1} nu  is
chi-square with 2 dof, so a detection is accepted iff d^2 < chi2_{2}(0.99) = 9.21.
The normalised innovation squared (NIS) averaged over a track is a consistency
test for the choice of q and sigma.

Rauch-Tung-Striebel smoother (offline):
    C_k = P_k F^T (P_{k+1|k})^{-1} ,
    s_k^s = s_k + C_k (s_{k+1}^s - s_{k+1|k}) ,
    P_k^s = P_k + C_k (P_{k+1}^s - P_{k+1|k}) C_k^T .
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CHI2_2DOF_99 = 9.2103


def ca_matrices(dt: float, q: float, dim: int = 2):
    F1 = np.array([[1, dt, dt * dt / 2], [0, 1, dt], [0, 0, 1]])
    Q1 = q * np.array([[dt ** 5 / 20, dt ** 4 / 8, dt ** 3 / 6],
                       [dt ** 4 / 8, dt ** 3 / 3, dt ** 2 / 2],
                       [dt ** 3 / 6, dt ** 2 / 2, dt]])
    # state ordering (u, v, u', v', u'', v'') = kron(F1, I_dim)
    I = np.eye(dim)
    return np.kron(F1, I), np.kron(Q1, I)


@dataclass
class TrackResult:
    filtered: np.ndarray        # (T, 6)
    filtered_cov: np.ndarray    # (T, 6, 6)
    smoothed: np.ndarray
    smoothed_cov: np.ndarray
    used: np.ndarray            # (T,) bool: a measurement was associated
    meas_index: np.ndarray      # (T,) index into that frame's detections or -1
    nis: np.ndarray             # (T,) NaN where no update


class BallKalman:
    def __init__(self, dt: float, q: float = 5e5, sigma_px: float = 2.0, gate: float = CHI2_2DOF_99):
        self.dt, self.q, self.sigma = dt, q, sigma_px
        self.F, self.Q = ca_matrices(dt, q)
        self.H = np.zeros((2, 6))
        self.H[0, 0] = self.H[1, 1] = 1
        self.R = sigma_px ** 2 * np.eye(2)
        self.gate = gate

    def init_state(self, z0, z1=None, z2=None):
        s = np.zeros(6)
        P = np.diag([self.sigma ** 2] * 2 + [2000.0 ** 2] * 2 + [5000.0 ** 2] * 2)
        s[:2] = z0
        if z1 is not None:
            s[2:4] = (z1 - z0) / self.dt
            s[:2] = z1
            P[2:4, 2:4] = np.eye(2) * 2 * self.sigma ** 2 / self.dt ** 2
        if z2 is not None and z1 is not None:
            s[4:6] = (z2 - 2 * z1 + z0) / self.dt ** 2
            s[2:4] = (z2 - z1) / self.dt + s[4:6] * self.dt / 2  # backward-difference velocity at z2
            s[:2] = z2
            P[4:6, 4:6] = np.eye(2) * 6 * self.sigma ** 2 / self.dt ** 4
        return s, P

    def predict(self, s, P):
        return self.F @ s, self.F @ P @ self.F.T + self.Q

    def update(self, s, P, z):
        nu = z - self.H @ s
        S = self.H @ P @ self.H.T + self.R
        Si = np.linalg.inv(S)
        K = P @ self.H.T @ Si
        IKH = np.eye(6) - K @ self.H
        return s + K @ nu, IKH @ P @ IKH.T + K @ self.R @ K.T, float(nu @ Si @ nu)

    def mahalanobis(self, s, P, Z):
        S = self.H @ P @ self.H.T + self.R
        nu = Z - (self.H @ s)
        return np.einsum("ni,ij,nj->n", nu, np.linalg.inv(S), nu)

    def run(self, detections: list[np.ndarray], start: int | None = None, max_coast: int = 8,
            init_idx: tuple[int, int, int] = (0, 0, 0)) -> TrackResult:
        """detections[k]: (n_k, 2) candidate centres in frame k (may be empty).

        Initialise from the first three consecutive frames with a single
        consistent candidate (or the given `start`), then predict/gate/update,
        coasting through up to `max_coast` missed frames.
        """
        T = len(detections)
        xs = np.full((T, 6), np.nan)
        Ps = np.full((T, 6, 6), np.nan)
        xp_all = np.full((T, 6), np.nan)
        Pp_all = np.full((T, 6, 6), np.nan)
        used = np.zeros(T, bool)
        midx = -np.ones(T, int)
        nis = np.full(T, np.nan)
        k0 = start if start is not None else next(
            (k for k in range(T - 2) if all(len(detections[k + i]) for i in range(3))), None)
        if k0 is None:
            raise RuntimeError("no initialisation window found")
        z = [detections[k0 + i][init_idx[i]] for i in range(3)]
        s, P = self.init_state(*z)
        for i in range(3):
            used[k0 + i] = True
            midx[k0 + i] = init_idx[i]
        k = k0 + 2
        xs[k], Ps[k] = s, P
        xp_all[k], Pp_all[k] = s, P
        coast = 0
        for k in range(k0 + 3, T):
            s, P = self.predict(s, P)
            xp_all[k], Pp_all[k] = s, P
            Z = np.atleast_2d(detections[k]) if len(detections[k]) else np.zeros((0, 2))
            if len(Z):
                d2 = self.mahalanobis(s, P, Z)
                j = int(np.argmin(d2))
                if d2[j] < self.gate:
                    s, P, nis[k] = self.update(s, P, Z[j])
                    used[k], midx[k] = True, j
                    coast = 0
                else:
                    coast += 1
            else:
                coast += 1
            xs[k], Ps[k] = s, P
            if coast > max_coast:
                break
        valid = np.flatnonzero(np.isfinite(xs[:, 0]))
        sm, smP = self.rts(xs, Ps, xp_all, Pp_all, valid)
        return TrackResult(xs, Ps, sm, smP, used, midx, nis)

    def run_multi(self, detections: list[np.ndarray], max_cand: int = 3, accel_max: float = 40.0,
                  max_runs: int = 80, max_coast: int = 6) -> TrackResult:
        """Multi-hypothesis initialisation + bidirectional extension.

        Every window of 3 consecutive frames and every combination of their
        (top `max_cand`) candidates whose second difference |z2 - 2 z1 + z0| is
        below `accel_max` px (i.e. compatible with bounded image acceleration)
        seeds a filter; the hypothesis with the most associated detections wins
        (clutter yields short tracks, the ball a long smooth one).  The winner
        is then extended backwards in time by running the same CA filter on the
        time-reversed sequence (the CA model is time-reversible: F^{-1} is CA
        with dt -> -dt), recovering the frames before the first seed.
        """
        T = len(detections)
        seeds = []
        for k in range(T - 2):
            D = [np.atleast_2d(detections[k + i])[:max_cand] for i in range(3)]
            if any(len(d) == 0 for d in D):
                continue
            for a in range(len(D[0])):
                for b in range(len(D[1])):
                    for c in range(len(D[2])):
                        acc = np.linalg.norm(D[2][c] - 2 * D[1][b] + D[0][a])
                        vel = np.linalg.norm(D[2][c] - D[1][b])
                        if acc < accel_max and vel > 0.5:
                            seeds.append((acc, k, (a, b, c)))
        if not seeds:
            return self.run(detections, max_coast=max_coast)
        # spread the budget over time: best few seeds per window
        seeds.sort(key=lambda x: (x[1], x[0]))
        by_k = {}
        for acc, k, idx in seeds:
            by_k.setdefault(k, []).append((acc, idx))
        cand = [(k, v[0][1]) for k, v in by_k.items()]
        step = max(1, len(cand) // max_runs)
        best, best_n = None, -1
        for k, idx in cand[::step]:
            try:
                r = self.run(detections, start=k, max_coast=max_coast, init_idx=idx)
            except (RuntimeError, IndexError):
                continue
            n = int(r.used.sum())
            if n > best_n:
                best, best_n = r, n
        # backward extension from the first three used frames
        used_k = np.flatnonzero(best.used)
        k0 = used_k[0]
        if k0 >= 1 and len(used_k) >= 3 and np.all(np.diff(used_k[:3]) == 1):
            rev = [detections[k] for k in range(T - 1, -1, -1)]
            kr = T - 1 - used_k[2]
            idx = tuple(int(best.meas_index[used_k[2 - i]]) for i in range(3))
            rb = self.run(rev, start=kr, max_coast=max_coast, init_idx=idx)
            for kk in range(k0):
                kr_ = T - 1 - kk
                if rb.used[kr_]:
                    best.used[kk] = True
                    best.meas_index[kk] = rb.meas_index[kr_]
        return best

    def rts(self, xs, Ps, xp, Pp, valid):
        sm, smP = xs.copy(), Ps.copy()
        for k in valid[::-1][1:]:
            if k + 1 > valid[-1]:
                continue
            C = Ps[k] @ self.F.T @ np.linalg.inv(Pp[k + 1])
            sm[k] = xs[k] + C @ (sm[k + 1] - xp[k + 1])
            smP[k] = Ps[k] + C @ (smP[k + 1] - Pp[k + 1]) @ C.T
        return sm, smP
