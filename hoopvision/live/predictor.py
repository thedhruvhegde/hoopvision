r"""Streaming make/miss predictor: one observation in, one calibrated P(make) out.

After every observation the predictor

1. advances the recursive estimator (EKF or recursive Gauss-Newton), giving the
   current state s_k and covariance P_k;
2. propagates s_k to the descending rim-plane crossing (dynamics.rim_entry_prediction):
   entry point (x*, y*), entry angle alpha, time-to-rim tau*, and their
   delta-method covariance S = J P_k J^T;
3. evaluates the *physics* P(make) as the Gaussian probability of a clean
   entry, P_phys = Pr_{(x, y, alpha) ~ N(mu, S)}[ clean ];
4. maps physics features to a calibrated probability with a learned,
   time-to-rim dependent logistic map (calibration.TimeCalibrator).

Physics P(make).  Write the entry offset e = (x*, y*) - c_rim in the frame of
the predicted horizontal direction of travel u:  depth d = e . u (+ long),
lateral l = u x e.  Seen along the direction of travel, the hoop is an ellipse
with semi-axes R (lateral) and R sin(alpha) (depth), so the ball centre passes
without touching the rim iff (approximately, see physics/rim.py)

        (d / a_par(alpha))^2 + (l / a_perp)^2 < 1 ,
        a_par = R - r_b / sin(alpha) ,  a_perp = R - r_b .

("effective hoop").  The "disc" rule |e| < R - r_b is also reported, and so is a
"committed" region |e| < R - r_b/2: a ball whose centre crosses the rim plane there
cannot come back out (the make criterion of the collision simulator), so its
probability captures rim-ins that the clean-entry rules miss.  The
probability is an integral of a 3-D Gaussian over a non-linear region; we use
Monte Carlo with COMMON RANDOM NUMBERS: a fixed set of n standard-normal draws
z_j is mapped through mu + L z_j with L L^T = S (symmetric square root via
eigh, negative eigenvalues clipped).  Because the draws are fixed, P_phys(t)
is a smooth deterministic function of (mu, S) -- consecutive frames do not
jitter by Monte-Carlo noise -- and the cost is O(n) (n = 1024: ~0.1 ms).

The physics probability is known to be miscalibrated: rim-ins and bank shots
are counted as misses, and S is only as good as the noise model.  It is
therefore used as a feature, together with |d|, d, |l|, alpha, log entry-sd
and the predicted time-to-rim, of a calibration model fitted on held-out data.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .. import constants as C
from .dynamics import RimPrediction, rim_entry_prediction

_R, _RB = C.RIM_RADIUS, C.BALL_RADIUS


def _sqrtm_psd(S):
    w, V = np.linalg.eigh(0.5 * (S + S.T))
    return V * np.sqrt(np.clip(w, 0, None))


class PhysicsProbability:
    def __init__(self, n: int = 1024, seed: int = 12345, rim_center=C.RIM_CENTER):
        self.Z = np.random.default_rng(seed).standard_normal((n, 3))
        self.c = np.asarray(rim_center, float)

    def __call__(self, rim: RimPrediction) -> tuple[float, float, float]:
        """(P_effective_hoop, P_disc, P_committed) under the Gaussian entry distribution."""
        if not rim.reaches:
            return 0.0, 0.0, 0.0
        mu = np.r_[rim.point[:2], rim.angle]
        L = _sqrtm_psd(rim.S[:3, :3]) if rim.S is not None else np.zeros((3, 3))
        X = mu + self.Z @ L.T
        e = X[:, :2] - self.c[:2]
        u = rim.u
        d = e @ u
        l = u[0] * e[:, 1] - u[1] * e[:, 0]
        sa = np.sin(np.clip(X[:, 2], 1e-3, np.pi / 2))
        a_par = _R - _RB / sa
        eff = (a_par > 0) & ((d / np.where(a_par > 0, a_par, 1)) ** 2 + (l / (_R - _RB)) ** 2 < 1)
        rho = np.hypot(e[:, 0], e[:, 1])
        disc = rho < _R - _RB
        committed = rho < _R - 0.5 * _RB
        return float(eff.mean()), float(disc.mean()), float(committed.mean())


@dataclass
class LiveOutput:
    t: float
    status: str
    ready: bool
    state: np.ndarray | None = None
    cov: np.ndarray | None = None
    rim: RimPrediction | None = None
    p_phys: float = np.nan        # effective-hoop Gaussian probability
    p_disc: float = np.nan
    p_committed: float = np.nan
    p_cal: float = np.nan         # calibrated P(make)
    nis: float = np.nan
    nis_dof: int = 0
    compute_ms: float = np.nan    # wall time of this update (estimator + rim + probabilities)

    def features(self) -> np.ndarray:
        from .calibration import base_features
        return base_features(self.p_phys, self.rim, self.p_committed)


class LiveMakePredictor:
    """Wraps a recursive estimator; call ``update(t, z)`` once per observation."""

    def __init__(self, estimator, calibrator=None, n_mc: int = 1024, rim_center=C.RIM_CENTER):
        self.est = estimator
        self.cal = calibrator
        self.phys = PhysicsProbability(n_mc, rim_center=rim_center)
        self.rim_center = rim_center
        self.history: list[LiveOutput] = []

    def update(self, t: float, z) -> LiveOutput:
        t0 = time.perf_counter()
        status = self.est.step(t, z)
        if not self.est.initialised:
            out = LiveOutput(float(t), status, False)
        else:
            rim = rim_entry_prediction(self.est.s, self.est.P, self.est.k, rim_center=self.rim_center)
            pe, pd, pc = self.phys(rim)
            out = LiveOutput(float(t), status, True, self.est.s.copy(), self.est.P.copy(), rim, pe, pd, pc,
                             nis=self.est.last_nis, nis_dof=self.est.last_dof)
            if self.cal is not None:
                out.p_cal = float(self.cal.predict_one(out.features()))
        out.compute_ms = 1000 * (time.perf_counter() - t0)
        self.history.append(out)
        return out
