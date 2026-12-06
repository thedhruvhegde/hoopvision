r"""Rim-plane entry analysis, physics make/miss rules and their uncertainty.

Rim-plane crossing.  For the parabola z(tau) = z_0 + v_z tau - g tau^2 / 2 the
ball centre reaches the rim height h on the way DOWN at the larger root

    tau* = ( v_z + sqrt(v_z^2 - 2 g (h - z_0)) ) / g ,

which exists iff the apex height z_0 + v_z^2/(2g) >= h.

Entry descriptors at tau*:
    entry point  p = (x, y)   , offset vector  e = p - c_rim
    entry angle  theta = atan( |v_z| / |v_xy| )      (90 deg = vertical)
    entry speed  |v|
    depth error  e_par  = e . v_xy/|v_xy|   (+ long / - short)
    lateral error e_perp = e x v_xy/|v_xy|  (+ left / - right)

Geometric rules.
  * "Disc" rule (proposal):  made iff |e| < R_rim - r_ball.
  * "Effective hoop" rule: near the rim the path is nearly straight with
    direction d at angle theta below horizontal.  Projected onto the plane
    perpendicular to d, the hoop becomes an ellipse with semi-axes R (lateral)
    and R sin(theta) (depth), the ball a disc of radius r_b, and the centre's
    depth offset e_par becomes e_par sin(theta).  So the ball passes cleanly iff
          |e_perp| < R - r_b    and    |e_par| < R - r_b / sin(theta)
    (approximated jointly by an ellipse in (e_par, e_perp)).  The depth
    tolerance vanishes at sin(theta) = r_b / R, i.e. theta_min ~ 31.4 deg.
  * "Torus clearance" rule: the trajectory near the rim is sampled and the
    minimum distance from the ball centre to the rim circle (see
    dynamics.distance_to_rim_circle) is compared with r_ball + r_tube; a
    swish requires clearance > 0 AND an inside crossing.

Uncertainty.  For theta ~ N(theta_hat, Sigma), the probability of a clean
make is estimated by Monte-Carlo sampling of theta (exact for the nonlinear
map), and the delta method gives Sigma_e = J Sigma J^T for the entry point,
where J = d e / d theta is computed analytically:

    d tau*/d theta follows from implicit differentiation of z(tau*) = h:
        dz/d theta + (v_z - g tau*) d tau*/d theta = 0 .
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import constants as C
from .dynamics import distance_to_rim_circle


@dataclass
class Entry:
    reaches_rim: bool
    tau: float = np.nan
    point: np.ndarray | None = None       # (x, y, z) at the crossing
    velocity: np.ndarray | None = None
    angle_deg: float = np.nan
    speed: float = np.nan
    offset: float = np.nan                # |e| [m]
    depth_err: float = np.nan             # + long / - short [m]
    lateral_err: float = np.nan           # + left / - right [m]
    apex_height: float = np.nan
    clearance: float = np.nan             # min dist(ball centre, rim circle) - (r_b + r_tube)

    def as_features(self) -> dict:
        return {"entry_angle": self.angle_deg, "entry_speed": self.speed, "entry_offset": self.offset,
                "depth_err": self.depth_err, "lateral_err": self.lateral_err,
                "apex": self.apex_height, "clearance": self.clearance}


def crossing_time(theta: np.ndarray, h: float = C.RIM_HEIGHT, g: float = C.G) -> float:
    z0, vz = theta[2], theta[5]
    disc = vz ** 2 - 2 * g * (h - z0)
    if disc < 0:
        return np.nan
    return (vz + np.sqrt(disc)) / g


def entry_from_theta(theta: np.ndarray, rim_center=C.RIM_CENTER, with_clearance: bool = True) -> Entry:
    theta = np.asarray(theta, float)
    tau = crossing_time(theta, rim_center[2])
    p0, v0 = theta[:3], theta[3:]
    apex = p0[2] + max(v0[2], 0) ** 2 / (2 * C.G)
    if not np.isfinite(tau) or tau <= 0:
        return Entry(False, apex_height=apex)
    P = p0 + v0 * tau + 0.5 * C.GRAVITY * tau ** 2
    V = v0 + C.GRAVITY * tau
    vxy = V[:2]
    sp = np.linalg.norm(vxy)
    e = P[:2] - rim_center[:2]
    u = vxy / max(sp, 1e-12)
    ent = Entry(True, tau, P, V, float(np.degrees(np.arctan2(-V[2], sp))), float(np.linalg.norm(V)),
                float(np.linalg.norm(e)), float(e @ u), float(u[0] * e[1] - u[1] * e[0]), apex)
    if with_clearance:
        # sample the arc within +-0.25 s of the crossing
        taus = tau + np.linspace(-0.25, 0.08, 200)
        Xs = p0 + np.outer(taus, v0) + 0.5 * np.outer(taus ** 2, C.GRAVITY)
        ent.clearance = float(distance_to_rim_circle(Xs).min() - (C.BALL_RADIUS + C.RIM_TUBE_RADIUS))
    return ent


def entry_jacobian(theta: np.ndarray, h: float = C.RIM_HEIGHT) -> np.ndarray:
    r"""Analytic Jacobian of (x*, y*, entry angle [rad]) w.r.t. theta = (p0, v0).

    x*(theta) = x0 + vx tau*,  y* = y0 + vy tau*,
    tau*: z0 + vz tau - g tau^2/2 = h  =>  d tau/d theta = -(dz/d theta)/(vz - g tau)
          with dz/d theta = (0, 0, 1, 0, 0, tau).
    angle = atan2(-(vz - g tau), sqrt(vx^2 + vy^2)).
    """
    tau = crossing_time(theta, h)
    vx, vy, vz = theta[3:]
    vz_e = vz - C.G * tau
    dz = np.array([0, 0, 1, 0, 0, tau])
    dtau = -dz / vz_e
    J = np.zeros((3, 6))
    J[0] = np.array([1, 0, 0, tau, 0, 0]) + vx * dtau
    J[1] = np.array([0, 1, 0, 0, tau, 0]) + vy * dtau
    s = np.hypot(vx, vy)
    # angle = atan2(a, s), a = -vz_e = -(vz - g tau)
    a = -vz_e
    da = -(np.array([0, 0, 0, 0, 0, 1.0]) - C.G * dtau)
    ds = np.array([0, 0, 0, vx / s, vy / s, 0])
    J[2] = (s * da - a * ds) / (a * a + s * s)
    return J


def rule_disc(entry: Entry) -> bool:
    """The proposal's physics-only rule."""
    return bool(entry.reaches_rim and entry.offset < C.RIM_RADIUS - C.BALL_RADIUS)


def rule_effective_hoop(entry: Entry) -> bool:
    if not entry.reaches_rim:
        return False
    s = np.sin(np.radians(entry.angle_deg))
    a_par = C.RIM_RADIUS - C.BALL_RADIUS / max(s, 1e-9)
    a_perp = C.RIM_RADIUS - C.BALL_RADIUS
    if a_par <= 0:
        return False
    return bool((entry.depth_err / a_par) ** 2 + (entry.lateral_err / a_perp) ** 2 < 1)


def rule_torus(entry: Entry) -> bool:
    """Clean pass: inside crossing and no contact with the rim tube."""
    return bool(entry.reaches_rim and np.hypot(*entry.point[:2]) < C.RIM_RADIUS and entry.clearance > 0)


def make_probability(theta_hat, cov, n: int = 2000, rule=rule_disc, rng=None) -> float:
    """P(rule holds) under theta ~ N(theta_hat, cov), by Monte-Carlo."""
    rng = np.random.default_rng(0) if rng is None else rng
    S = rng.multivariate_normal(theta_hat, 0.5 * (cov + cov.T), size=n, method="eigh")
    hits = 0
    for th in S:
        e = entry_from_theta(th, with_clearance=(rule is rule_torus))
        hits += rule(e)
    return hits / n


def entry_covariance(theta_hat, cov) -> np.ndarray:
    """Delta-method covariance of (x*, y*, angle[rad])."""
    J = entry_jacobian(theta_hat)
    return J @ cov @ J.T


def disc_probability_gaussian(mean_xy, cov_xy, radius, n_r: int = 200, n_a: int = 256) -> float:
    r"""P(|X| < radius) for X ~ N(mean, cov) by polar quadrature:
        int_0^R int_0^{2 pi} N(r cos a, r sin a) r da dr
    (midpoint rule; the integrand is smooth so convergence is spectral in a)."""
    r = (np.arange(n_r) + 0.5) / n_r * radius
    a = (np.arange(n_a) + 0.5) / n_a * 2 * np.pi
    Rg, Ag = np.meshgrid(r, a, indexing="ij")
    P = np.stack([Rg * np.cos(Ag), Rg * np.sin(Ag)], -1) - mean_xy
    Si = np.linalg.inv(cov_xy)
    q = np.einsum("...i,ij,...j->...", P, Si, P)
    dens = np.exp(-0.5 * q) / (2 * np.pi * np.sqrt(np.linalg.det(cov_xy)))
    return float(np.sum(dens * Rg) * (radius / n_r) * (2 * np.pi / n_a))
