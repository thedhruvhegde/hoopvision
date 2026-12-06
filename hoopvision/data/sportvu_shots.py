r"""Shooter-anchored shot extraction from real SportVU events.

A SportVU "event" holds ~25 Hz moments around one play and can contain several
ball arcs (passes, the shot, the rebound, tip-ins).  We anchor the shot to the
shooter:

  * hand-off frames  H = { k : |ball_xy(k) - shooter_xy(k)| < r_hand  and  z(k) < 9 ft }
  * arrival frames   A = { k : |ball_xy(k) - hoop_xy| < 2.5 ft and 8 < z(k) < 13 ft }
  * the shot is the pair (i, j): j = first arrival frame, i = last hand-off frame
    before j with  t(j) - t(i) < 3 s.  The flight is frames i+1 .. j.

Duplicate timestamps (events overlap) are removed; frames whose time step is not
~40 ms are treated as gaps.  The flight is fitted with the closed-form
gravity-fixed model (data/sportvu.py), and shots are rejected if the fit is
poor (rmse > 0.5 ft), too short (< 6 frames), or the apex is below the rim.
"""
from __future__ import annotations

import numpy as np

from .sportvu import G_FT, HOOPS, fit_ballistic_ft


def event_arrays(event: dict, shooter_id: int, with_clock: bool = False):
    t, ball, sh, clk = [], [], [], []
    for m in event.get("moments", []):
        b = s = None
        for ent in m[5]:
            if ent[0] == -1:
                b = ent[2:5]
            elif ent[1] == shooter_id:
                s = ent[2:4]
        if b is not None:
            t.append(m[1] / 1000.0)
            ball.append(b)
            sh.append(s if s is not None else [np.nan, np.nan])
            clk.append(m[0] * 10000 - m[2])  # monotone: quarter*1e4 - seconds remaining
    if not t:
        return None
    t, ball, sh, clk = np.asarray(t), np.asarray(ball, float), np.asarray(sh, float), np.asarray(clk, float)
    o = np.argsort(t, kind="stable")
    t, ball, sh, clk = t[o], ball[o], sh[o], clk[o]
    keep = np.r_[True, np.diff(t) > 1e-3]
    if with_clock:
        return t[keep], ball[keep], sh[keep], clk[keep]
    return t[keep], ball[keep], sh[keep]


def find_shots(t, ball, sh, r_hand=4.0, max_flight=3.0):
    """All (i0, i1, hoop) hand-off -> hoop-arrival candidates in an event."""
    dh = np.linalg.norm(ball[:, None, :2] - HOOPS[None, :, :2], axis=2)
    hoop_i = np.argmin(dh, axis=1)
    near = dh[np.arange(len(t)), hoop_i]
    arrive = (near < 2.5) & (ball[:, 2] > 8) & (ball[:, 2] < 13)
    starts = np.flatnonzero(arrive & ~np.r_[False, arrive[:-1]])  # first frame of each arrival
    hand = (np.linalg.norm(ball[:, :2] - sh, axis=1) < r_hand) & (ball[:, 2] < 9.5)
    out = []
    for j in starts:
        cand = np.flatnonzero(hand[:j] & (t[:j] > t[j] - max_flight))
        if len(cand) == 0:
            continue
        i = cand[-1]
        if j - i < 6 or np.any(np.diff(t[i + 1:j + 1]) > 0.1):
            continue
        out.append((i + 1, j, HOOPS[hoop_i[j]]))
    return out


def find_shot(t, ball, sh, **kw):
    c = find_shots(t, ball, sh, **kw)
    return c[0] if c else None


def shot_record(t, ball, sh, max_rmse=0.5, shot=None):
    """Fit and describe one candidate shot (default: the first candidate).
    Returns a dict, or a string giving the reason for rejection."""
    f = shot if shot is not None else find_shot(t, ball, sh)
    if f is None:
        return "no hand-off->hoop arc"
    i0, i1, hoop = f
    # Pre-contact flight = hand-off .. first arrival in the 2.5 ft cylinder (rim contact
    # needs |d| < r_rim + r_ball ~ 1.15 ft, so these frames are free flight).  Later
    # frames are added one at a time only while they agree with the arc fitted so far
    # (|prediction error| < 0.4 ft): this keeps the descent through the rim plane for
    # clean shots and stops at the first rim/backboard contact for misses.
    k = i1
    while k + 1 < len(t) and k - i1 < 12 and t[k + 1] - t[k] < 0.1:
        th_k, _, _ = fit_ballistic_ft(t[i0:k + 1], ball[i0:k + 1])
        tau_n = t[k + 1] - t[i0]
        pred = th_k[:3] + th_k[3:] * tau_n + np.array([0, 0, -0.5 * G_FT * tau_n ** 2])
        if np.linalg.norm(pred - ball[k + 1]) > 0.4:
            break
        k += 1
        if ball[k, 2] < hoop[2] - 0.5:
            break
    tt, P = t[i0:k + 1], ball[i0:k + 1]
    if len(tt) < 6:
        return "too few frames"
    theta, cov, rmse = fit_ballistic_ft(tt, P)
    if rmse > max_rmse:
        return "poor ballistic fit"
    p0, v0 = theta[:3], theta[3:]
    apex = p0[2] + max(v0[2], 0) ** 2 / (2 * G_FT)
    disc = v0[2] ** 2 - 2 * G_FT * (hoop[2] - p0[2])
    if disc < 0 or apex < hoop[2] + 0.3:
        return "arc below rim"
    tau = (v0[2] + np.sqrt(disc)) / G_FT
    Pc = p0 + v0 * tau + np.array([0, 0, -0.5 * G_FT * tau ** 2])
    Vc = v0 + np.array([0, 0, -G_FT * tau])
    sp = np.hypot(Vc[0], Vc[1])
    u = Vc[:2] / max(sp, 1e-9)
    e = Pc[:2] - hoop[:2]
    # release: back-extrapolate the arc to where it is 2 ft (an arm's reach) from the
    # shooter's tracked body position (a quadratic in tau on the horizontal plane)
    shp = sh[i0] if np.all(np.isfinite(sh[i0])) else ball[i0, :2]
    w = p0[:2] - shp
    a2, b2, c2 = v0[:2] @ v0[:2], 2 * w @ v0[:2], w @ w - 1.0  # 1 ft from the body centre
    disc_r = b2 * b2 - 4 * a2 * c2
    tr = (-b2 - np.sqrt(disc_r)) / (2 * a2) if disc_r >= 0 and a2 > 0 else 0.0
    tr = float(np.clip(tr, -0.2, 0.0))
    Xr = p0 + v0 * tr + np.array([0, 0, -0.5 * G_FT * tr ** 2])
    Vr = v0 + np.array([0, 0, -G_FT * tr])
    rel = Xr[:2] - hoop[:2]
    # 1-sigma of the rim-plane entry point by the delta method on the closed-form fit
    J = np.zeros((2, 6))
    dz = np.array([0, 0, 1, 0, 0, tau])
    vz_e = v0[2] - G_FT * tau
    dtau = -dz / vz_e
    J[0] = np.array([1, 0, 0, tau, 0, 0]) + v0[0] * dtau
    J[1] = np.array([0, 1, 0, 0, tau, 0]) + v0[1] * dtau
    S = J @ cov @ J.T
    return {
        "n_frames": int(len(tt)), "fit_rmse_ft": rmse, "flight_s": float(tt[-1] - tt[0]),
        "obs_to_rim_s": float(tt[0] + tau - tt[-1]),
        "release_height_ft": float(Xr[2]), "release_speed_fts": float(np.linalg.norm(Vr)),
        "release_angle_deg": float(np.degrees(np.arctan2(Vr[2], np.hypot(Vr[0], Vr[1])))),
        "release_x_ft": float(rel[0]), "release_y_ft": float(rel[1]),
        "apex_ft": float(apex), "entry_angle_deg": float(np.degrees(np.arctan2(-Vc[2], sp))),
        "entry_speed_fts": float(np.linalg.norm(Vc)), "depth_err_ft": float(e @ u),
        "lateral_err_ft": float(u[0] * e[1] - u[1] * e[0]), "entry_offset_ft": float(np.linalg.norm(e)),
        "entry_sd_ft": float(np.sqrt(np.trace(S))), "tv_distance_ft": float(np.linalg.norm(rel)),
        "shooter_distance_ft": float(np.linalg.norm(shp - hoop[:2])), "i0": int(i0),
        "arc_t": (tt - tt[0]).round(4).tolist(), "arc_xyz": P.round(3).tolist(), "hoop": hoop.tolist(),
    }


def drag_refit(rec: dict) -> dict | None:
    """Refit a stored arc with the quadratic-drag ODE (exact sensitivities, LM on 3-D
    residuals) in metres, in the hoopvision world frame (rim centre at (0,0,3.048)),
    and recompute the rim-plane entry.  Removes the drag bias of the parabola fit."""
    from .. import constants as C
    from ..optim.lm import levenberg_marquardt
    from ..physics.drag_fit import entry_drag, integrate_sensitivity
    FT = 0.3048
    t = np.asarray(rec["arc_t"])
    P = (np.asarray(rec["arc_xyz"]) - np.asarray(rec["hoop"])) * FT + C.RIM_CENTER
    th0, _, _ = fit_ballistic_ft(t, np.asarray(rec["arc_xyz"]))
    th0 = np.r_[(th0[:3] - np.asarray(rec["hoop"])) * FT + C.RIM_CENTER, th0[3:] * FT]

    def res(th):
        return (integrate_sensitivity(th, t)[0] - P).ravel()

    def jac(th):
        return integrate_sensitivity(th, t)[2][:, :3, :].reshape(-1, 6)

    r = levenberg_marquardt(res, th0, jac, max_iters=30)
    ent, _ = entry_drag(r.x, with_clearance=False)
    if not ent.reaches_rim:
        return None
    return {"drag_depth_err_ft": ent.depth_err / FT, "drag_lateral_err_ft": ent.lateral_err / FT,
            "drag_entry_angle_deg": ent.angle_deg, "drag_fit_rmse_ft": float(np.sqrt(np.mean(r.residuals ** 2))) / FT}


# ------------------------------------------------------------------ league-scale helpers (additive)
def event_arrays_all(event: dict):
    """Parse one event ONCE for every player on the floor.

    Returns (t, ball, players, clk) with the same de-duplication, ordering and
    last-entry-wins semantics as :func:`event_arrays`; ``players`` maps player_id ->
    (n, 2) array of court xy (NaN where the player is absent), so that
    ``event_arrays(event, pid, True) == (t, ball, players.get(pid, nan), clk)``.
    Returns None if the ball is never seen.  Vectorised: all entity rows of the event
    are converted to one (N, 5) array and scattered to frames with NumPy indexing.
    """
    moments = event.get("moments", [])
    if not moments:
        return None
    try:
        lens = np.fromiter((len(m[5]) for m in moments), int, len(moments))
        E = np.array([ent[:5] for m in moments for ent in m[5]], float).reshape(-1, 5)
    except (ValueError, TypeError):
        return _event_arrays_all_slow(event)
    M = len(moments)
    midx = np.repeat(np.arange(M), lens)
    isb = E[:, 0] == -1
    ball = np.full((M, 3), np.nan)
    has = np.zeros(M, bool)
    ball[midx[isb]] = E[isb, 2:5]  # repeated indices: last assignment wins
    has[midx[isb]] = True
    if not has.any():
        return None
    t = np.array([m[1] for m in moments], float) / 1000.0
    clk = np.array([m[0] * 10000 - m[2] for m in moments], float)
    sel = np.flatnonzero(has)
    o = sel[np.argsort(t[sel], kind="stable")]
    keep = np.r_[True, np.diff(t[o]) > 1e-3]
    idx = o[keep]
    pos = np.full(M, -1)
    pos[idx] = np.arange(len(idx))
    players = {}
    P = E[~isb]
    pm = midx[~isb]
    for p in np.unique(P[:, 1]):
        r = P[:, 1] == p
        a = np.full((M, 2), np.nan)
        a[pm[r]] = P[r, 2:4]
        players[int(p)] = a[idx]
    return t[idx], ball[idx], players, clk[idx]


def _event_arrays_all_slow(event: dict):
    t, ball, clk, rows = [], [], [], []
    for m in event.get("moments", []):
        b = None
        pl = {}
        for ent in m[5]:
            if ent[0] == -1:
                b = ent[2:5]
            else:
                pl[ent[1]] = ent[2:4]
        if b is not None:
            t.append(m[1] / 1000.0)
            ball.append(b)
            clk.append(m[0] * 10000 - m[2])
            rows.append(pl)
    if not t:
        return None
    t, ball, clk = np.asarray(t), np.asarray(ball, float), np.asarray(clk, float)
    o = np.argsort(t, kind="stable")
    keep = np.r_[True, np.diff(t[o]) > 1e-3]
    idx = o[keep]
    players = {}
    for p in sorted({p for r in rows for p in r}):
        a = np.full((len(idx), 2), np.nan)
        for n, k in enumerate(idx):
            v = rows[k].get(p)
            if v is not None:
                a[n] = v
        players[p] = a
    return t[idx], ball[idx], players, clk[idx]


def _drag_rhs(S, k, g):
    V = S[..., 3:]
    sp = np.sqrt((V * V).sum(-1, keepdims=True))
    return np.concatenate([V, g - k * sp * V], axis=-1)


def _rk4_to(S, dt, k, g, h):
    n = max(int(np.ceil(dt / h - 1e-9)), 1)
    s = dt / n
    for _ in range(n):
        k1 = _drag_rhs(S, k, g)
        k2 = _drag_rhs(S + 0.5 * s * k1, k, g)
        k3 = _drag_rhs(S + 0.5 * s * k2, k, g)
        k4 = _drag_rhs(S + s * k3, k, g)
        S = S + s / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return S


def drag_positions_batch(thetas, t, k=None, h=0.01):
    """Vectorised RK4 of the quadratic-drag ODE for several initial states.

    thetas (m, 6) = (X0, V0) at t[0] in metres; t (n,) increasing sample times.
    Returns positions (m, n, 3).  The step is h or smaller so that every sample
    time is hit exactly (no interpolation error)."""
    from .. import constants as C
    k = C.DRAG_K if k is None else k
    g = C.GRAVITY
    S = np.asarray(thetas, float).copy()
    out = np.empty((S.shape[0], len(t), 3))
    out[:, 0] = S[:, :3]
    for i in range(1, len(t)):
        S = _rk4_to(S, t[i] - t[i - 1], k, g, h)
        out[:, i] = S[:, :3]
    return out


def drag_refit_fast(rec: dict, h: float = 0.02, max_iters: int = 15, h_cross: float = 0.01) -> dict | None:
    r"""Fast equivalent of :func:`drag_refit` (same model, frame and outputs).

    Gauss-Newton with Levenberg damping on the 3-D residuals
        r(theta) = X_drag(t_i; theta) - P_i ,  theta = (X0, V0) in metres,
    where the Jacobian is formed by forward differences, all 7 trajectories
    (theta and its 6 perturbations) being integrated in one vectorised RK4 pass
    (step <= 20 ms; drag is ~0.1 g so RK4 truncation error is < 1e-7 m).
    The rim-plane crossing is found by integrating on a 10 ms grid past the apex
    and refining the descending z = 3.048 m root with a cubic Hermite step
    (positions + velocities at both ends), as in ``physics.drag_fit.entry_drag``.
    ~30x faster than ``drag_refit``; agreement on real arcs is checked in
    tests/test_analytics.py and reported in results/league/report.md.
    """
    from .. import constants as C
    from ..physics.drag_fit import hermite_crossing
    FT = 0.3048
    k, g = C.DRAG_K, C.GRAVITY
    t = np.asarray(rec["arc_t"], float)
    t = t - t[0]
    hoop = np.asarray(rec["hoop"], float)
    P = (np.asarray(rec["arc_xyz"], float) - hoop) * FT + C.RIM_CENTER
    th0, _, _ = fit_ballistic_ft(t, np.asarray(rec["arc_xyz"], float))
    th = np.r_[(th0[:3] - hoop) * FT + C.RIM_CENTER, th0[3:] * FT]
    eps = np.array([1e-4] * 3 + [1e-4] * 3)
    lam = 1e-3

    def resid(thetas):
        return drag_positions_batch(thetas, t, k, h) - P[None]

    R = resid(th[None])[0].ravel()
    cost = R @ R
    for _ in range(max_iters):
        pert = th[None] + np.diag(eps)
        Rp = resid(np.vstack([th[None], pert]))
        R = Rp[0].ravel()
        J = ((Rp[1:].reshape(6, -1) - R[None]) / eps[:, None]).T
        A, b = J.T @ J, J.T @ R
        improved = False
        for _ in range(6):
            step = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), b)
            Rn = resid((th + step)[None])[0].ravel()
            cn = Rn @ Rn
            if cn < cost:
                th, cost, lam, improved = th + step, cn, max(lam / 3, 1e-9), True
                break
            lam *= 4
        if not improved or np.max(np.abs(step)) < 1e-7:
            break
    rmse = float(np.sqrt(cost / R.size))
    # forward to the descending rim-plane crossing
    hh = h_cross
    S = th.copy()
    tc = 0.0
    prev = S
    passed_apex = S[5] < 0
    found = False
    for _ in range(int(3.0 / hh)):
        nxt = _rk4_to(S[None], hh, k, g, hh)[0]
        if nxt[5] < 0:
            passed_apex = True
        if passed_apex and S[2] >= C.RIM_HEIGHT > nxt[2]:
            prev, found = S, True
            break
        S, tc = nxt, tc + hh
    if not found:
        return None
    tcross = hermite_crossing(0.0, hh, prev, nxt, C.RIM_HEIGHT, k)
    Sc = _rk4_to(prev[None], tcross, k, g, hh)[0] if tcross > 0 else prev
    Pc, Vc = Sc[:3], Sc[3:]
    sp = np.hypot(Vc[0], Vc[1])
    e = Pc[:2] - C.RIM_CENTER[:2]
    u = Vc[:2] / sp
    return {"drag_depth_err_ft": float(e @ u) / FT, "drag_lateral_err_ft": float(u[0] * e[1] - u[1] * e[0]) / FT,
            "drag_entry_angle_deg": float(np.degrees(np.arctan2(-Vc[2], sp))), "drag_fit_rmse_ft": rmse / FT}
