r"""Ball dynamics with aerodynamic drag, rim/backboard collisions and aiming.

Equations of motion (quadratic drag, no spin):

    dX/dt = V ,     dV/dt = g - k |V| V ,     k = rho C_d A / (2 m) ~ 0.0215 1/m .

At 8 m/s drag decelerates the ball by k v^2 ~ 1.4 m/s^2 (~14 % of g), which
matters for a pure-parabola fit. The fitted (p0, v0) absorb most of it (the
estimator sees an "effective" parabola); we measure the remaining bias in
the ablations and offer a drag-aware fit.

Integration: classical 4th-order Runge-Kutta (local error O(h^5)).

Collisions.  The rim is a torus: a circle of radius R_rim (centre c, normal z)
swept by a tube of radius r_tube.  The closest point on the circle to a point P
is  q = c + R_rim (P - c)_xy / |(P - c)_xy| , so the ball touches the rim when
|P - q| < r_ball + r_tube, with contact normal n = (P - q)/|P - q|.  The
backboard is the plane y = y_bb.  On contact we apply an impulse with
coefficient of restitution e and Coulomb-free tangential damping mu_t:
    v_n' = -e v_n ,    v_t' = (1 - mu_t) v_t .
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import constants as C


def accel(v: np.ndarray, k: float = C.DRAG_K, g: np.ndarray = C.GRAVITY) -> np.ndarray:
    return g - k * np.linalg.norm(v) * v


def rk4_step(x, v, h, k=C.DRAG_K, g=C.GRAVITY):
    def f(_x, _v):
        return _v, accel(_v, k, g)
    k1x, k1v = f(x, v)
    k2x, k2v = f(x + 0.5 * h * k1x, v + 0.5 * h * k1v)
    k3x, k3v = f(x + 0.5 * h * k2x, v + 0.5 * h * k2v)
    k4x, k4v = f(x + h * k3x, v + h * k3v)
    return (x + h / 6 * (k1x + 2 * k2x + 2 * k3x + k4x),
            v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v))


def integrate(x0, v0, times, k=C.DRAG_K, g=C.GRAVITY, h=1e-3):
    """Positions/velocities at the requested (increasing) times, starting at times[0]."""
    times = np.asarray(times, float)
    X = np.zeros((len(times), 3))
    V = np.zeros((len(times), 3))
    x, v, t = np.asarray(x0, float), np.asarray(v0, float), times[0]
    X[0], V[0] = x, v
    for i in range(1, len(times)):
        while t < times[i] - 1e-12:
            dt = min(h, times[i] - t)
            x, v = rk4_step(x, v, dt, k, g)
            t += dt
        X[i], V[i] = x, v
    return X, V


# ----------------------------------------------------------------- collisions
def rim_contact(P: np.ndarray):
    """Signed gap between ball surface and rim tube, and the contact normal."""
    d = P - C.RIM_CENTER
    rho = np.hypot(d[0], d[1])
    if rho < 1e-9:
        q = C.RIM_CENTER + np.array([C.RIM_RADIUS, 0, 0])
    else:
        q = C.RIM_CENTER + C.RIM_RADIUS * np.array([d[0] / rho, d[1] / rho, 0.0])
    w = P - q
    dist = np.linalg.norm(w)
    return dist - (C.BALL_RADIUS + C.RIM_TUBE_RADIUS), w / max(dist, 1e-12)


def distance_to_rim_circle(P: np.ndarray) -> np.ndarray:
    """Vectorised distance from points (N,3) to the rim circle: sqrt((rho - R)^2 + h^2)."""
    d = np.atleast_2d(P) - C.RIM_CENTER
    rho = np.hypot(d[:, 0], d[:, 1])
    return np.hypot(rho - C.RIM_RADIUS, d[:, 2])


@dataclass
class ShotOutcome:
    made: bool
    times: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    n_rim_hits: int
    n_board_hits: int
    swish: bool


def simulate_shot(x0, v0, fps_internal: float = 2000.0, t_max: float = 3.0,
                  restitution: float = 0.55, tangential_loss: float = 0.25,
                  k: float = C.DRAG_K, rng=None) -> ShotOutcome:
    """Simulate a shot to its outcome with RK4 + impulse collisions.

    The shot is MADE if the ball centre crosses the rim plane downward while
    strictly inside the rim circle (rho < R_rim - r_ball/2, i.e. it has
    committed to the basket) -- after that it cannot come back up through the net.
    """
    h = 1.0 / fps_internal
    x, v = np.asarray(x0, float).copy(), np.asarray(v0, float).copy()
    ts, xs, vs = [0.0], [x.copy()], [v.copy()]
    rim_hits = board_hits = 0
    made = False
    t = 0.0
    in_contact_rim = in_contact_board = False
    while t < t_max:
        x_prev = x
        x, v = rk4_step(x, v, h, k)
        t += h
        # rim collision
        gap, n = rim_contact(x)
        if gap < 0:
            vn = v @ n
            if vn < 0 and not in_contact_rim:
                v = v - (1 + restitution) * vn * n
                vt = v - (v @ n) * n
                v = v - tangential_loss * vt
                rim_hits += 1
            x = x - gap * n  # project out of penetration
            in_contact_rim = True
        else:
            in_contact_rim = False
        # backboard (plane y = BACKBOARD_Y, finite rectangle)
        if (x[1] - C.BALL_RADIUS < C.BACKBOARD_Y and abs(x[0]) < C.BACKBOARD_WIDTH / 2
                and C.BACKBOARD_BOTTOM < x[2] < C.BACKBOARD_BOTTOM + C.BACKBOARD_HEIGHT):
            if v[1] < 0 and not in_contact_board:
                v[1] = -restitution * v[1]
                v[[0, 2]] *= (1 - 0.5 * tangential_loss)
                board_hits += 1
            x[1] = C.BACKBOARD_Y + C.BALL_RADIUS
            in_contact_board = True
        else:
            in_contact_board = False
        ts.append(t)
        xs.append(x.copy())
        vs.append(v.copy())
        # made basket test: downward crossing of rim plane inside the hoop
        if x_prev[2] >= C.RIM_HEIGHT > x[2] and v[2] < 0:
            rho = np.hypot(x[0], x[1])
            if rho < C.RIM_RADIUS - 0.5 * C.BALL_RADIUS:
                made = True
                # follow through the net for a few frames for rendering
                v = np.array([0.15 * v[0], 0.15 * v[1], 0.6 * v[2]])  # the net kills horizontal speed
                for _ in range(int(0.25 * fps_internal)):
                    x, v = rk4_step(x, v, h, k)
                    t += h
                    ts.append(t); xs.append(x.copy()); vs.append(v.copy())
                break
        if x[2] < C.RIM_HEIGHT - 1.2 and v[2] < 0:
            break
    return ShotOutcome(made, np.array(ts), np.array(xs), np.array(vs), rim_hits, board_hits,
                       made and rim_hits == 0 and board_hits == 0)


# --------------------------------------------------------------------- aiming
def drag_free_launch(x0, target, entry_angle_deg: float) -> np.ndarray:
    r"""Launch velocity of a drag-free parabola from x0 through `target` that
    arrives at a given descent angle theta.

    Let s = horizontal distance, dz = target_z - x0_z, T = time of flight,
    u = horizontal speed.  Then s = u T, and at the target
        dz = v_z T - g T^2 / 2 ,  v_z - g T = -u tan(theta) .
    Eliminating v_z: dz = -u tan(theta) T + g T^2 / 2, and with T = s/u:
        u^2 = g s^2 / (2 (dz + s tan theta)) .
    """
    x0, target = np.asarray(x0, float), np.asarray(target, float)
    dxy = target[:2] - x0[:2]
    s = np.linalg.norm(dxy)
    dz = target[2] - x0[2]
    th = np.radians(entry_angle_deg)
    den = 2 * (dz + s * np.tan(th))
    if den <= 0:
        raise ValueError("unreachable entry angle")
    u = np.sqrt(C.G * s ** 2 / den)
    T = s / u
    vz = (dz + 0.5 * C.G * T ** 2) / T
    return np.array([*(u * dxy / s), vz])


def aim_with_drag(x0, target, entry_angle_deg: float, k: float = C.DRAG_K, iters: int = 20) -> np.ndarray:
    """Shooting method: correct the drag-free launch velocity so that the DRAG
    trajectory passes through `target`.  Newton iteration on the 2-D miss vector
    at the target's height, with a finite-difference Jacobian w.r.t. (speed
    scale, elevation)."""
    v = drag_free_launch(x0, target, entry_angle_deg)

    def miss(vv):
        X, _ = integrate(x0, vv, np.linspace(0, 3, 3001), k=k)
        z = X[:, 2] - target[2]
        apex = int(np.argmax(X[:, 2]))
        idx = np.flatnonzero((z[apex:-1] >= 0) & (z[apex + 1:] < 0))
        if len(idx) == 0:
            return np.array([np.nan, np.nan])
        i = apex + idx[0]
        a = z[i] / (z[i] - z[i + 1])
        P = X[i] + a * (X[i + 1] - X[i])
        d = target[:2] - x0[:2]
        d /= np.linalg.norm(d)
        e = P[:2] - target[:2]
        return np.array([e @ d, d[0] * e[1] - d[1] * e[0]])  # (long/short, left/right)

    for _ in range(iters):
        m = miss(v)
        if not np.all(np.isfinite(m)):
            v = v * 1.02
            continue
        if np.linalg.norm(m) < 1e-4:
            break
        # long/short corrected by speed scale; lateral corrected by yaw
        eps = 1e-3
        m2 = miss(v * (1 + eps))
        dlong = (m2[0] - m[0]) / eps
        v = v * (1 - m[0] / dlong) if abs(dlong) > 1e-9 else v
        yaw = -m[1] / max(np.linalg.norm(target[:2] - x0[:2]), 1e-6)
        c, s_ = np.cos(yaw), np.sin(yaw)
        v = np.array([c * v[0] - s_ * v[1], s_ * v[0] + c * v[1], v[2]])
    return v


def fit_with_drag(cam, uv, t, theta0, diam=None, sigma_px=1.5, sigma_d=1.5, k=C.DRAG_K, fit_k=False):
    """ML fit of the DRAG model (initial state, optionally k) by LM with a
    finite-difference Jacobian through the RK4 integrator."""
    from ..optim.lm import levenberg_marquardt
    t = np.asarray(t, float)
    uv = np.asarray(uv, float)

    def resid(p):
        kk = p[6] if fit_k else k
        X, _ = integrate(p[:3], p[3:6], t - t[0], k=kk, h=2e-3)  # state is at t[0]
        pred, Z = cam.project(X, return_depth=True)
        r = ((pred - uv) / sigma_px).ravel()
        if diam is not None:
            r = np.concatenate([r, (cam.f * C.BALL_DIAMETER / Z - diam) / sigma_d])
        return r

    p0 = np.concatenate([theta0, [k]]) if fit_k else np.asarray(theta0, float)
    res = levenberg_marquardt(resid, p0, max_iters=30)
    return res
