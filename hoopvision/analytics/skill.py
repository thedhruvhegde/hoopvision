r"""Shooting-skill model on the rim-plane entry point, with empirical-Bayes shrinkage.

Notation.  Shot i of player j has rim-plane entry error (from the drag-ODE refit)
    d_i  depth error  (+ long / - short, along the horizontal velocity)   [ft]
    l_i  lateral error (+ left / - right)                                 [ft]
    th_i entry angle (deg), and shot distance r_i (shot chart, ft).

1. League distance curves.  Spread grows with distance, so a 3-point shooter would look
   "imprecise" next to a mid-range shooter for free.  We fit league curves by least squares
       E[x | r] = m_x(r) = a0 + a1 r + a2 r^2 ,      E[(x - m_x)^2 | r] = v_x(r) = b0 + b1 r + b2 r^2
   (second regression on squared residuals; clipped to stay positive) and standardise
       z_i = (x_i - m_x(r_i)) / sqrt(v_x(r_i)) .
   The *precision index* of a player is the sd of his z's: 1 = league average at his shot mix,
   0.9 = 10 % tighter than the league at the same distances.  Tracking calibration differs by
   arena, so z is also divided by a multiplicative arena factor (``arena_factors``: a two-way
   arena x player model of |z|, identifiable because players visit many arenas).

2. Empirical-Bayes variances (normal / scaled-inverse-chi^2 model, Smyth 2004 "limma").
       s_j^2 | sigma_j^2 ~ sigma_j^2 chi^2_{nu_j} / nu_j ,   nu_j = n_j - 1
       sigma_j^2 ~ Scale-inv-chi^2(d0, s0^2)   (= InvGamma(d0/2, d0 s0^2 / 2))
   Marginally s_j^2 / s0^2 ~ F(nu_j, d0), so (d0, s0^2) are fitted by maximising
       sum_j log f_F(s_j^2 / s0^2; nu_j, d0) - log s0^2 .
   Posterior (conjugate):  sigma_j^2 | s_j^2 ~ Scale-inv-chi^2(d0 + nu_j, (d0 s0^2 + nu_j s_j^2)/(d0 + nu_j)),
   i.e. the moderated variance  ~s_j^2 = (d0 s0^2 + nu_j s_j^2) / (d0 + nu_j)  -- a precision-weighted
   average of the league prior and the player's own sample, with d0 playing the role of
   "prior shots".  Credible intervals for sigma_j are square roots of InvGamma quantiles.
   (If the players were all identical, d0 -> infinity and every player is shrunk to s0.)

3. Empirical-Bayes means (normal-normal, for aim bias and mean entry angle).
       ybar_j | mu_j ~ N(mu_j, se_j^2),  se_j^2 = s_j^2 / n_j ,    mu_j ~ N(m, tau^2)
   (m, tau^2) by maximum marginal likelihood  ybar_j ~ N(m, tau^2 + se_j^2);
   posterior  mu_j | ybar_j ~ N(m + B_j (ybar_j - m), B_j se_j^2),  B_j = tau^2 / (tau^2 + se_j^2).

4. Make model  P(make | d, l, th).  Physically, a ball that does not touch the rim must
   pass through the *effective hoop*: along the direction of travel the rim's opening
   projects to R - r_b / sin(th) (R = 0.75 ft rim radius, r_b = 0.39 ft ball radius),
   laterally to R - r_b.  With  T_d(th) = R - r_b/sin th,  T_l = R - r_b  we use the normalised
   radius  rho^2 = ((d - c)/T_d)^2 + (l / T_l)^2 , where c is a fitted "sweet spot" offset
   (shots slightly long go in more often than shots slightly short -- the back rim
   and backboard help).  Rim-in bounces make the true boundary soft, so the model is
       logit p = b0 + b1 rho + b2 rho^2 + b3 d + b4 th                          ("physical")
   compared by cross-validated log loss with a generic quadratic logistic in (d, l, th)
       logit p = b0 + b1 d + b2 d^2 + b3 l^2 + b4 |l| + b5 th + b6 d^2 th        ("quadratic")
   with both feature sets together ("combined"), and with a piecewise-linear (hinge) spline in rho
   with knots at rho = 0.5, 1, 1.5, 2, 3, 5 plus hinges in the radial offset |e| at R and R + r_b
   (front-rim contact), which lets P(make) fall to ~0 for balls that hit the front rim squarely
       logit p = b0 + sum_k b_k max(rho - k, 0) + b' [d, max(d,0), th, |e|, max(|e|-R,0), max(|e|-R-r_b,0), l^2]
   ("spline").  The model with the lowest CV log loss is used (the spline on the real data).

5. Arc-based expected FG%.  Two versions:
   * xFG_arc (rim-luck removed): the mean of p_hat(d_i, l_i, th_i) over a player's shots -- what his
     arcs "should" have produced; removes the make/miss coin flip *given* the arc.
   * xFG_skill: the make model integrated over the player's (shrunk) entry distribution
       xFG_j = E[ p(d, l, th) ],  d ~ N(mu_d, sigma_d^2), l ~ N(mu_l, sigma_l^2), th ~ N(mu_th, sigma_th^2)
     by Gauss-Hermite quadrature (independent axes; the d-l correlation is ~0 in the data).
     To make it fast enough for thousands of random split-halves, xFG is tabulated on a grid
     of (mu_d, sigma_d, sigma_l_eff, mu_th) with sigma_l_eff^2 = sigma_l^2 + mu_l^2 (the lateral
     dependence is through l^2) and sigma_th fixed at its league within-player value, then
     interpolated multilinearly (max table error checked against direct quadrature in tests).
   * xFG_neutral: xFG_skill for a league-average shot mix -- the player's precision indices
     times the league sds, his bias, and his distance-adjusted entry angle.  This ranks
     *skill*, not shot selection.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, special, stats

from ..learning.logistic import LogisticRegression
from ..learning.metrics import log_loss, roc_auc

RIM_R_FT = 0.75
BALL_R_FT = 0.39
NON_JUMP = ("Bank", "Hook", "Layup", "Dunk", "Tip", "Alley", "Putback", "Finger")


# ------------------------------------------------------------------ data selection
def jump_shot_mask(df, min_dist: float = 8.0):
    """Jump shots (no bank shots, hooks, layups, dunks, tips) of at least `min_dist` ft."""
    act = df["action"].astype(str)
    bad = np.zeros(len(df), bool)
    for w in NON_JUMP:
        bad |= act.str.contains(w, case=False).to_numpy()
    return (~bad) & (df["chart_dist_ft"].to_numpy() >= min_dist)


def primary_columns(df):
    """Add d, l, th (drag-refit rim-plane values) as the primary measurements."""
    df = df.copy()
    df["d"] = df["drag_depth_err_ft"]
    df["l"] = df["drag_lateral_err_ft"]
    df["th"] = df["drag_entry_angle_deg"]
    return df


# ------------------------------------------------------------------ league curves
@dataclass
class DistanceCurve:
    """m(r) and v(r) as quadratics in distance (see module docstring, section 1)."""
    mean_coef: np.ndarray
    var_coef: np.ndarray
    r_lo: float = 8.0
    r_hi: float = 30.0

    @classmethod
    def fit(cls, r, x):
        r, x = np.asarray(r, float), np.asarray(x, float)
        A = np.column_stack([np.ones_like(r), r, r * r])
        mc, *_ = np.linalg.lstsq(A, x, rcond=None)
        res2 = (x - A @ mc) ** 2
        vc, *_ = np.linalg.lstsq(A, res2, rcond=None)
        return cls(mc, vc, float(np.percentile(r, 1)), float(np.percentile(r, 99)))

    def _A(self, r):
        r = np.clip(np.asarray(r, float), self.r_lo, self.r_hi)
        return np.column_stack([np.ones_like(r), r, r * r])

    def mean(self, r):
        return self._A(r) @ self.mean_coef

    def var(self, r):
        return np.maximum(self._A(r) @ self.var_coef, 1e-4)

    def z(self, r, x):
        return (np.asarray(x, float) - self.mean(r)) / np.sqrt(self.var(r))


# ------------------------------------------------------------------ empirical Bayes
@dataclass
class EBVariance:
    """Scale-inverse-chi^2 prior on per-player variances, fitted by marginal ML."""
    s0sq: float
    d0: float

    @classmethod
    def fit(cls, s2, nu):
        s2, nu = np.asarray(s2, float), np.asarray(nu, float)
        ok = (nu > 0) & (s2 > 0)
        s2, nu = s2[ok], nu[ok]

        def nll(p):
            ls0, ld0 = p
            s0, d0 = np.exp(ls0), np.exp(ld0)
            return -np.sum(stats.f.logpdf(s2 / s0, nu, d0) - np.log(s0))

        best = None
        for ld0 in np.log([3, 10, 30, 100, 300, 1000]):
            r = optimize.minimize(nll, [np.log(np.median(s2)), ld0], method="Nelder-Mead",
                                  options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 2000})
            if best is None or r.fun < best.fun:
                best = r
        s0, d0 = np.exp(best.x)
        return cls(float(s0), float(min(d0, 1e6)))

    def posterior(self, s2, nu, q=(0.05, 0.5, 0.95)):
        """Moderated variance, posterior mean of sigma^2 and quantiles of sigma."""
        s2, nu = np.asarray(s2, float), np.asarray(nu, float)
        a = (self.d0 + nu) / 2
        b = (self.d0 * self.s0sq + nu * s2) / 2
        mod = 2 * b / (self.d0 + nu)
        # sigma^2 ~ InvGamma(a, b): quantile_p(sigma^2) = b / gammaincinv(a, 1 - p)
        qs = {p: np.sqrt(b / special.gammaincinv(a, 1 - p)) for p in q}
        return mod, qs

    def shrink_weight(self, nu):
        """Weight on the player's own sample variance: nu / (nu + d0)."""
        return np.asarray(nu, float) / (np.asarray(nu, float) + self.d0)


@dataclass
class EBMean:
    """Normal-normal shrinkage of player means (aim bias, mean entry angle)."""
    m: float
    tau2: float

    @classmethod
    def fit(cls, ybar, se2):
        ybar, se2 = np.asarray(ybar, float), np.asarray(se2, float)

        def nll(lt):
            t2 = np.exp(lt)
            w = 1 / (t2 + se2)
            m = np.sum(w * ybar) / np.sum(w)
            return 0.5 * np.sum(np.log(t2 + se2) + w * (ybar - m) ** 2)

        r = optimize.minimize_scalar(nll, bounds=(np.log(1e-8), np.log(max(np.var(ybar) * 10, 1e-6))),
                                     method="bounded")
        t2 = float(np.exp(r.x))
        w = 1 / (t2 + se2)
        return cls(float(np.sum(w * ybar) / np.sum(w)), t2)

    def posterior(self, ybar, se2):
        B = self.tau2 / (self.tau2 + np.asarray(se2, float))
        return self.m + B * (np.asarray(ybar, float) - self.m), B * np.asarray(se2, float), B


# ------------------------------------------------------------------ make model
def _features(d, l, th, kind, c=0.1):
    d, l, th = np.asarray(d, float), np.asarray(l, float), np.asarray(th, float)
    out = []
    if kind in ("physical", "combined"):
        Td = np.maximum(RIM_R_FT - BALL_R_FT / np.sin(np.radians(np.clip(th, 20, 89))), 0.02)
        Tl = RIM_R_FT - BALL_R_FT
        rho = np.sqrt(((d - c) / Td) ** 2 + (l / Tl) ** 2)
        out += [rho, rho ** 2, d, th]
    tc = (th - 47.0) / 5.0
    if kind == "spline":
        Td = np.maximum(RIM_R_FT - BALL_R_FT / np.sin(np.radians(np.clip(th, 20, 89))), 0.02)
        rho = np.sqrt(((d - c) / Td) ** 2 + (l / (RIM_R_FT - BALL_R_FT)) ** 2)
        e = np.hypot(d, l)
        out += [rho] + [np.maximum(rho - k, 0) for k in (0.5, 1, 1.5, 2, 3, 5)]
        out += [d, np.maximum(d, 0), th, e, np.maximum(e - RIM_R_FT, 0), np.maximum(e - RIM_R_FT - BALL_R_FT, 0), l * l]
    if kind == "quadratic":
        out += [d, d * d, l * l, np.abs(l), th, d * d * tc]
    elif kind == "combined":
        out += [d * d, l * l, np.abs(l), d * d * tc]
    return np.stack(out, axis=-1)


@dataclass
class MakeModel:
    kind: str = "physical"
    c: float = 0.1
    lam: float = 1e-3
    lr: LogisticRegression = field(default=None, repr=False)

    def fit(self, d, l, th, y):
        if self.kind in ("physical", "combined", "spline"):
            # profile the sweet-spot offset c on a grid (1-D, the logistic is convex given c)
            best = None
            for c in np.arange(-0.15, 0.351, 0.025):
                lr = LogisticRegression(lam=self.lam).fit(_features(d, l, th, self.kind, c), y)
                if best is None or lr.loglik_ > best[0]:
                    best = (lr.loglik_, c, lr)
            _, self.c, self.lr = best
        else:
            self.lr = LogisticRegression(lam=self.lam).fit(_features(d, l, th, self.kind), y)
        return self

    def predict(self, d, l, th):
        d, l, th = np.broadcast_arrays(np.asarray(d, float), np.asarray(l, float), np.asarray(th, float))
        X = _features(d.ravel(), l.ravel(), th.ravel(), self.kind, self.c)
        return self.lr.predict_proba(X).reshape(d.shape)


def compare_make_models(d, l, th, y, folds=5, seed=0, extra=None, base_kind="best"):
    """CV log loss / AUC of the candidate make models. `extra`: dict name -> (n, k) extra
    features appended to the combined model (e.g. distance) to test whether they add."""
    rng = np.random.default_rng(seed)
    f = rng.permutation(len(y)) % folds
    out = {}
    for kind in ("physical", "quadratic", "combined", "spline"):
        p = np.zeros(len(y))
        for k in range(folds):
            tr, te = f != k, f == k
            p[te] = MakeModel(kind).fit(d[tr], l[tr], th[tr], y[tr]).predict(d[te], l[te], th[te])
        out[kind] = {"log_loss": log_loss(y, p), "auc": roc_auc(y, p), "brier": float(np.mean((p - y) ** 2))}
    if base_kind == "best":
        base_kind = min(out, key=lambda k: out[k]["log_loss"])
    for name, X in (extra or {}).items():
        p = np.zeros(len(y))
        m = MakeModel(base_kind)
        for k in range(folds):
            tr, te = f != k, f == k
            m.fit(d[tr], l[tr], th[tr], y[tr])
            F = np.column_stack([_features(d, l, th, base_kind, m.c), X])
            lr = LogisticRegression(lam=1e-3).fit(F[tr], y[tr])
            p[te] = lr.predict_proba(F[te])
        out[f"{base_kind} + {name}"] = {"log_loss": log_loss(y, p), "auc": roc_auc(y, p),
                                      "brier": float(np.mean((p - y) ** 2))}
    return out


# ------------------------------------------------------------------ expected FG%
def gh_nodes(n):
    """Gauss-Hermite nodes/weights for E[f(X)], X ~ N(0, 1)."""
    x, w = np.polynomial.hermite_e.hermegauss(n)
    return x, w / w.sum()


def xfg_quadrature(model, mu_d, sd_d, mu_l, sd_l, mu_th, sd_th, n=(16, 16, 8)):
    """E[p(d, l, th)] under independent normals (vectorised over players)."""
    xd, wd = gh_nodes(n[0])
    xl, wl = gh_nodes(n[1])
    xt, wt = gh_nodes(n[2])
    W = wd[:, None, None] * wl[None, :, None] * wt[None, None, :]
    mu_d, sd_d, mu_l, sd_l, mu_th, sd_th = (np.atleast_1d(np.asarray(v, float)) for v in
                                            (mu_d, sd_d, mu_l, sd_l, mu_th, sd_th))
    out = np.empty(np.broadcast(mu_d, sd_d, mu_l, sd_l, mu_th, sd_th).shape)
    args = np.broadcast_arrays(mu_d, sd_d, mu_l, sd_l, mu_th, sd_th)
    for i in range(out.size):
        a = [v.flat[i] for v in args]
        D = a[0] + a[1] * xd[:, None, None]
        L = a[2] + a[3] * xl[None, :, None]
        T = a[4] + a[5] * xt[None, None, :]
        out.flat[i] = float(np.sum(W * model.predict(D, L, T)))
    return out


@dataclass
class XFGTable:
    """xFG on a grid of (mu_d, sd_d, sd_l_eff, mu_th) for fixed sd_th; multilinear interpolation."""
    grid: tuple
    values: np.ndarray
    sd_th: float

    @classmethod
    def build(cls, model, sd_th, mu_d=np.linspace(-0.8, 0.8, 17), sd_d=np.linspace(0.15, 1.3, 24),
              sd_l=np.linspace(0.1, 1.0, 19), mu_th=np.linspace(38, 58, 11), step=0.025):
        """p is evaluated ONCE on a fine (d, l, th) lattice (step 0.025 ft; the effective hoop is
        ~0.2 ft wide, too narrow for low-order Gauss-Hermite at large sd), then the normal
        expectations are tensor contractions with discretised normal weights:
            xFG[a, b, c, e] = sum_{i,j,k} w_d(i; mu_a, sd_b) w_l(j; sd_c) w_th(k; mu_e) P[i, j, k]."""
        dg = np.arange(-4.0, 4.0 + 1e-9, step)
        lg = np.arange(-3.0, 3.0 + 1e-9, step)
        tg = np.arange(mu_th[0] - 4 * sd_th, mu_th[-1] + 4 * sd_th + 1e-9, 0.5)
        P = model.predict(dg[:, None, None], lg[None, :, None], tg[None, None, :])  # (I, J, K)

        def w(grid, mu, sd):
            e = np.exp(-0.5 * ((grid[None, :] - np.asarray(mu)[:, None]) / np.asarray(sd)[:, None]) ** 2)
            return e / e.sum(1, keepdims=True)
        Wl = w(lg, np.zeros(len(sd_l)), sd_l)                        # (C, J)
        Wt = w(tg, mu_th, np.full(len(mu_th), sd_th))                 # (E, K)
        Q = np.einsum("ijk,cj,ek->ice", P, Wl, Wt)                    # (I, C, E)
        MD, SD = np.meshgrid(mu_d, sd_d, indexing="ij")
        Wd = w(dg, MD.ravel(), SD.ravel()).reshape(len(mu_d), len(sd_d), len(dg))
        V = np.einsum("abi,ice->abce", Wd, Q)
        return cls((mu_d, sd_d, sd_l, mu_th), V, float(sd_th))

    def __call__(self, mu_d, sd_d, mu_l, sd_l, mu_th):
        from scipy.interpolate import RegularGridInterpolator
        if not hasattr(self, "_f"):
            self._f = RegularGridInterpolator(self.grid, self.values, method="linear")
        sl = np.sqrt(np.asarray(sd_l, float) ** 2 + np.asarray(mu_l, float) ** 2)
        pts = np.broadcast_arrays(np.asarray(mu_d, float), np.asarray(sd_d, float), sl, np.asarray(mu_th, float))
        pts = [np.clip(p, g[0], g[-1]) for p, g in zip(pts, self.grid)]
        return self._f(np.stack([p.ravel() for p in pts], -1)).reshape(pts[0].shape)


def clean_entry(d, l, th, c=0.0):
    """Ball centre inside the effective hoop: |d - c| < R - r_b/sin(th) and |l| < R - r_b."""
    Td = RIM_R_FT - BALL_R_FT / np.sin(np.radians(np.clip(th, 20, 89)))
    return (np.abs(np.asarray(d) - c) < np.maximum(Td, 0)) & (np.abs(np.asarray(l)) < RIM_R_FT - BALL_R_FT)


# ------------------------------------------------------------------ per-player stats
def group_stats(pid, x, w=None):
    """Per-group n, mean, unbiased variance via bincount.  pid: integer codes 0..G-1."""
    w = np.ones(len(x)) if w is None else w.astype(float)
    G = int(pid.max()) + 1 if len(pid) else 0
    n = np.bincount(pid, w, G)
    s1 = np.bincount(pid, w * x, G)
    s2 = np.bincount(pid, w * x * x, G)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = s1 / n
        v = (s2 - n * m * m) / (n - 1)
    return n, m, v


def quality_mask(t, max_offset_ft=3.0, max_extrap_s=0.3):
    """Consistency of the fitted rim crossing with the observed hoop arrival.

    The arc is cut at (or a few frames after) the first frame inside the 2.5-ft hoop cylinder at
    8-13 ft, so a correct fit must cross the rim plane within ~3 ft of the rim centre and within
    a fraction of a second of the last observed frame.  Crossings farther out (|e| > 3 ft) or
    extrapolated > 0.3 s are tracking glitches (a few games have corrupted ball heights); they
    are ~0.3 % of tracked shots but dominate the variance of the arenas they occur in."""
    off = np.hypot(t["drag_depth_err_ft"].to_numpy(float), t["drag_lateral_err_ft"].to_numpy(float))
    return (off <= max_offset_ft) & (t["obs_to_rim_s"].to_numpy(float) <= max_extrap_s)


def arena_factors(home, pid, absz, iters=25):
    r"""Multiplicative arena ("park") factors for the spread of standardised errors.

    Model  E|z_i| = exp(a_{h(i)} + b_{p(i)})  (arena h, player p), fitted by alternating
    closed-form updates  a_h = log( sum_{i in h} |z_i| / sum_{i in h} exp(b_{p(i)}) )  and the same for
    b_p; players move between arenas, so arena calibration and shooter skill are separable.
    Returns {arena: exp(a_h)} normalised to a shot-weighted geometric mean of 1."""
    home = np.asarray(home)
    ah, hi = np.unique(home, return_inverse=True)
    _, pi = np.unique(np.asarray(pid), return_inverse=True)
    a, b = np.zeros(len(ah)), np.zeros(pi.max() + 1)
    S_h = np.bincount(hi, absz, len(ah))
    S_p = np.bincount(pi, absz, len(b))
    for _ in range(iters):
        a = np.log(S_h / np.bincount(hi, np.exp(b[pi]), len(ah)))
        b = np.log(np.maximum(S_p, 1e-12) / np.bincount(pi, np.exp(a[hi]), len(b)))
    a -= np.average(a, weights=np.bincount(hi, minlength=len(ah)))
    return dict(zip(ah.tolist(), np.exp(a).tolist()))


@dataclass
class League:
    """Everything fitted at league level: distance curves, make model, xFG table, EB priors."""
    curves: dict
    model: MakeModel
    table: XFGTable
    sd_th_within: float
    ref: dict
    arena: dict = field(default_factory=dict)

    @classmethod
    def fit(cls, t, kind="combined", build_table=True, arena_adjust=True):
        """t: tracked jump shots with columns d, l, th, chart_dist_ft, made, player_id."""
        r = t["chart_dist_ft"].to_numpy()
        curves = {k: DistanceCurve.fit(r, t[k].to_numpy()) for k in
                  ("d", "l", "th", "release_angle_deg", "release_height_ft")}
        model = MakeModel(kind).fit(t["d"].to_numpy(), t["l"].to_numpy(), t["th"].to_numpy(), t["made"].to_numpy())
        pid = t["player_id"].astype("category").cat.codes.to_numpy()
        zth = t["th"].to_numpy() - curves["th"].mean(r)
        n, _, v = group_stats(pid, zth)
        sd_th = float(np.sqrt(np.nansum((n - 1) * v) / np.sum(n[n > 1] - 1)))
        table = XFGTable.build(model, sd_th) if build_table else None
        ref = {"sd_d": float(t["d"].std()), "sd_l": float(t["l"].std()), "mu_d": float(t["d"].mean()),
               "th": float(t["th"].mean()), "fg": float(t["made"].mean())}
        lg = cls(curves, model, table, sd_th, ref)
        if arena_adjust and "home" in t:
            z = lg.shot_z(t)
            lg.arena = {"d": arena_factors(t["home"], t["player_id"], np.abs(z["zd"])),
                        "l": arena_factors(t["home"], t["player_id"], np.abs(z["zl"]))}
        return lg

    def shot_z(self, t):
        r = t["chart_dist_ft"].to_numpy()
        fd = fl = 1.0
        if self.arena and "home" in t:
            fd = t["home"].map(self.arena["d"]).fillna(1.0).to_numpy()
            fl = t["home"].map(self.arena["l"]).fillna(1.0).to_numpy()
        return {"zd": self.curves["d"].z(r, t["d"].to_numpy()) / fd,
                "zl": self.curves["l"].z(r, t["l"].to_numpy()) / fl,
                "th_res": t["th"].to_numpy() - self.curves["th"].mean(r),
                "ra_res": t["release_angle_deg"].to_numpy() - self.curves["release_angle_deg"].mean(r),
                "rh_res": t["release_height_ft"].to_numpy() - self.curves["release_height_ft"].mean(r),
                "p_arc": self.model.predict(t["d"].to_numpy(), t["l"].to_numpy(), t["th"].to_numpy()),
                "clean": clean_entry(t["d"].to_numpy(), t["l"].to_numpy(), t["th"].to_numpy(),
                                     self.model.c).astype(float)}


def raw_player_metrics(league: League, pid, sh: dict, w=None, min_n=3, G=None):
    """Unshrunk per-player metrics from per-shot arrays (used for split-half reliability).

    sh: dict of per-shot arrays d, l, th, made, zd, zl, th_res, ra_res, p_arc.  pid: integer codes;
    w: optional 0/1 weights selecting the shots to use; G: number of players (default max code + 1)."""
    w = np.ones(len(pid)) if w is None else np.asarray(w, float)
    if G is not None and len(pid):
        pid, w = np.r_[pid, G - 1], np.r_[w, 0.0]
        sh = {k: np.r_[np.asarray(v, float), 0.0] for k, v in sh.items()}
    n, md, vd = group_stats(pid, sh["d"], w)
    _, ml, vl = group_stats(pid, sh["l"], w)
    _, mth, _ = group_stats(pid, sh["th"], w)
    _, mthr, _ = group_stats(pid, sh["th_res"], w)
    _, _, vzd = group_stats(pid, sh["zd"], w)
    _, _, vzl = group_stats(pid, sh["zl"], w)
    _, _, vra = group_stats(pid, sh["ra_res"], w)
    _, fg, _ = group_stats(pid, np.asarray(sh["made"], float), w)
    _, parc, _ = group_stats(pid, sh["p_arc"], w)
    _, azd, _ = group_stats(pid, np.abs(sh["zd"]), w)
    _, azl, _ = group_stats(pid, np.abs(sh["zl"]), w)
    _, cln, _ = group_stats(pid, sh["clean"], w)
    out = {"prec_d_abs": azd * np.sqrt(np.pi / 2), "prec_l_abs": azl * np.sqrt(np.pi / 2), "clean_rate": cln,
           "n": n, "fg": fg, "mean_d": md, "mean_l": ml, "sd_d": np.sqrt(vd), "sd_l": np.sqrt(vl),
           "prec_d": np.sqrt(vzd), "prec_l": np.sqrt(vzl), "entry_angle": mth, "entry_angle_adj": mthr,
           "release_sd": np.sqrt(vra), "xfg_arc": parc}
    if league.table is not None:
        with np.errstate(invalid="ignore"):
            out["xfg_skill"] = league.table(np.nan_to_num(md), np.nan_to_num(np.sqrt(vd), nan=0.5), np.nan_to_num(ml),
                                            np.nan_to_num(np.sqrt(vl), nan=0.4), np.nan_to_num(mth, nan=47))
            out["xfg_neutral"] = league.table(np.nan_to_num(md), np.nan_to_num(np.sqrt(vzd), nan=1) * league.ref["sd_d"],
                                              np.nan_to_num(ml), np.nan_to_num(np.sqrt(vzl), nan=1) * league.ref["sd_l"],
                                              league.ref["th"] + np.nan_to_num(mthr))
    bad = n < min_n
    for k in out:
        if k != "n":
            out[k] = np.where(bad, np.nan, out[k])
    return out


def player_skill_table(t, league: League, attempts=None):
    """Shrunk per-player skill estimates with 90 % credible intervals.

    t: tracked jump shots (columns d, l, th, made, chart_dist_ft, release_*, player_id, player).
    attempts: optional per-player bookkeeping frame (index player_id) merged in."""
    import pandas as pd
    t = t.reset_index(drop=True)
    codes = t["player_id"].astype("category")
    pid = codes.cat.codes.to_numpy()
    pids = codes.cat.categories.to_numpy()
    z = league.shot_z(t)
    sh = {"d": t["d"].to_numpy(), "l": t["l"].to_numpy(), "th": t["th"].to_numpy(),
          "made": t["made"].to_numpy(), **z}
    raw = raw_player_metrics(league, pid, sh, min_n=2)
    n = raw["n"]
    nu = n - 1
    ok = n >= 10
    res = pd.DataFrame({"player_id": pids, "n_tracked": n.astype(int)})
    names = t.groupby("player_id")["player"].first()
    res["player"] = names.reindex(pids).to_numpy()
    res["team"] = t.groupby("player_id")["team"].agg(lambda s: s.mode().iloc[0]).reindex(pids).to_numpy()
    res["fg_tracked"] = raw["fg"]
    res["xfg_arc"] = raw["xfg_arc"]
    priors = {}
    # variances: raw-ft depth/lateral sds, precision indices, release consistency
    for key, var in (("sd_d", raw["sd_d"] ** 2), ("sd_l", raw["sd_l"] ** 2), ("prec_d", raw["prec_d"] ** 2),
                     ("prec_l", raw["prec_l"] ** 2), ("release_sd", raw["release_sd"] ** 2)):
        eb = EBVariance.fit(var[ok], nu[ok])
        priors[key] = eb
        mod, q = eb.posterior(np.where(ok, var, eb.s0sq), np.where(ok, nu, 0))
        res[f"{key}_raw"] = np.sqrt(var)
        res[key] = q[0.5]
        res[f"{key}_lo"], res[f"{key}_hi"] = q[0.05], q[0.95]
    # means: aim bias (depth, lateral) and distance-adjusted entry angle
    for key, x in (("bias_d", sh["d"]), ("bias_l", sh["l"]), ("entry_angle_adj", sh["th_res"]),
                   ("entry_angle", sh["th"])):
        nn, m, v = group_stats(pid, x)
        se2 = np.where(ok, v / nn, np.inf)
        eb = EBMean.fit(m[ok], se2[ok])
        priors[key] = eb
        pm, pv, _ = eb.posterior(np.where(ok, m, eb.m), np.where(ok, se2, 1e9))
        res[f"{key}_raw"] = m
        res[key] = pm
        res[f"{key}_lo"], res[f"{key}_hi"] = pm - 1.645 * np.sqrt(pv), pm + 1.645 * np.sqrt(pv)
    # expected FG% from the shrunk entry distribution (own mix and league-neutral mix)
    T = league.table
    res["xfg_skill"] = T(res["bias_d"], res["sd_d"], res["bias_l"], res["sd_l"], res["entry_angle"])
    res["xfg_neutral"] = T(res["bias_d"], res["prec_d"] * league.ref["sd_d"], res["bias_l"],
                           res["prec_l"] * league.ref["sd_l"], league.ref["th"] + res["entry_angle_adj"])
    # posterior uncertainty of xFG: propagate the 90 % intervals of the precisions
    # (depth precision dominates; lateral and bias held at their posterior medians)
    lo = T(res["bias_d"], res["prec_d_hi"] * league.ref["sd_d"], res["bias_l"],
           res["prec_l_hi"] * league.ref["sd_l"], league.ref["th"] + res["entry_angle_adj"])
    hi = T(res["bias_d"], res["prec_d_lo"] * league.ref["sd_d"], res["bias_l"],
           res["prec_l_lo"] * league.ref["sd_l"], league.ref["th"] + res["entry_angle_adj"])
    res["xfg_neutral_lo"], res["xfg_neutral_hi"] = lo, hi
    if attempts is not None:
        res = res.merge(attempts, left_on="player_id", right_index=True, how="left")
    res.attrs["priors"] = priors
    return res


def attempts_bookkeeping(df_jump):
    """Selection-bias bookkeeping per player: chart attempts vs tracked, FG% of each."""
    g = df_jump.groupby("player_id")
    out = g.agg(attempts=("made", "size"), fg_all=("made", "mean"), tracked=("tracked", "sum"),
                fg3a=("is3", "sum"))
    out["fg_tracked_chart"] = df_jump[df_jump.tracked].groupby("player_id")["made"].mean()
    out["fg_untracked"] = df_jump[~df_jump.tracked].groupby("player_id")["made"].mean()
    out["fg3_all"] = df_jump[df_jump.is3 == 1].groupby("player_id")["made"].mean()
    out["track_rate"] = out["tracked"] / out["attempts"]
    return out


def shrunk_xfg(league: League, m: dict, min_n: int = 10):
    """EB-shrunk xFG (own mix and neutral mix) from window metrics m (output of
    raw_player_metrics or reliability.metrics_from_window).  Priors are fitted on the same window,
    so no information from outside the window is used beyond the league make model."""
    n = np.asarray(m.get("n_tracked", m.get("n")), float)
    ok = (n >= min_n) & np.isfinite(m["sd_d"]) & np.isfinite(m["prec_d"])
    nu = np.where(ok, n - 1, 0)
    out = {}
    for k in ("sd_d", "sd_l", "prec_d", "prec_l"):
        v = np.asarray(m[k], float) ** 2
        eb = EBVariance.fit(v[ok], nu[ok])
        mod, _ = eb.posterior(np.where(ok, v, eb.s0sq), nu)
        out[k] = np.sqrt(mod)
    for k, sdk in (("mean_d", "sd_d"), ("mean_l", "sd_l"), ("entry_angle", None), ("entry_angle_adj", None)):
        x = np.asarray(m[k], float)
        sd = np.asarray(m[sdk], float) if sdk else np.full(len(x), league.sd_th_within)
        se2 = np.where(ok, sd ** 2 / np.maximum(n, 1), 1e9)
        eb = EBMean.fit(x[ok], se2[ok])
        out[k], _, _ = eb.posterior(np.where(ok, x, eb.m), se2)
    T = league.table
    xs = T(out["mean_d"], out["sd_d"], out["mean_l"], out["sd_l"], out["entry_angle"])
    xn = T(out["mean_d"], out["prec_d"] * league.ref["sd_d"], out["mean_l"], out["prec_l"] * league.ref["sd_l"],
           league.ref["th"] + out["entry_angle_adj"])
    return np.where(ok, xs, np.nan), np.where(ok, xn, np.nan)
