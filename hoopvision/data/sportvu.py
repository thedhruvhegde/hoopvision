r"""SportVU (2015-16 NBA) optical-tracking loader, shot extraction and features.

Data format (the public dump of 2015-16 games, one JSON per game):
    {"gameid", "gamedate", "events": [{"eventId", "home", "visitor",
        "moments": [[quarter, unix_ms, game_clock_s, shot_clock, null,
                     [[team_id, player_id, x, y, z], ...]], ...]}]}
The ball is the entry with team_id == -1; x in [0, 94] ft, y in [0, 50] ft,
z in ft, 25 Hz.  Hoop centres: (5.25, 25, 10) and (88.75, 25, 10) ft.
Shot outcomes come from the NBA play-by-play (EVENTMSGTYPE 1 = made,
2 = missed), joined on eventId == EVENTNUM.

Trajectory features from a gravity-fixed fit.  With g = 32.174 ft/s^2 known,
the ballistic model is LINEAR in its 6 parameters:
    x(t) = x0 + vx t ,  y(t) = y0 + vy t ,  z(t) + g t^2/2 = z0 + vz t ,
so each axis is an ordinary least-squares line fit (normal equations of the
Vandermonde matrix [1, t]); residual variance gives the parameter covariance
sigma^2 (A^T A)^{-1}.  The fit window runs from the start of the final
monotone rise in z (the release) to the descending rim-plane crossing.

Per-shooter question: do trajectory features explain makes beyond location?
Nested logistic models
    M0: logit p = b0 + b1 dist + b2 dist^2 + b3 |angle|
    M1: M0 + entry angle + apex + release speed + |depth err| + |lateral err|
compared by (i) the likelihood-ratio test G = 2 (ll_1 - ll_0) ~ chi2_5,
(ii) cross-validated AUC with DeLong's test, and (iii) Brier score.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

FT = 0.3048
G_FT = 32.174
HOOPS = np.array([[5.25, 25.0, 10.0], [88.75, 25.0, 10.0]])
RIM_R_FT = 0.75
BALL_R_FT = 0.39


@dataclass
class ShotTrack:
    game_id: str
    event_id: int
    shooter_id: int | None
    t: np.ndarray          # s
    xyz: np.ndarray        # ft
    made: int | None = None


def load_game(path: str) -> dict:
    with open(path) as fh:
        return json.load(fh)


def ball_track(event: dict) -> tuple[np.ndarray, np.ndarray]:
    """(t, xyz) of the ball in one event; duplicate timestamps removed."""
    ts, P = [], []
    for m in event.get("moments", []):
        for ent in m[5]:
            if ent[0] == -1:
                ts.append(m[1] / 1000.0)
                P.append(ent[2:5])
                break
    if not ts:
        return np.zeros(0), np.zeros((0, 3))
    ts, P = np.asarray(ts), np.asarray(P, float)
    order = np.argsort(ts)
    ts, P = ts[order], P[order]
    keep = np.r_[True, np.diff(ts) > 1e-6]
    return ts[keep] - ts[keep][0], P[keep]


def segment_shot(t, P, min_apex=11.0):
    """Indices [i0, i1] of the shot flight: the highest arc above `min_apex` ft that
    ends near a hoop; i0 = start of its final monotone rise, i1 = first frame
    after the apex below rim height (or the frame nearest the hoop)."""
    if len(t) < 10:
        return None
    z = P[:, 2]
    cand = np.flatnonzero((z[1:-1] >= z[:-2]) & (z[1:-1] >= z[2:]) & (z[1:-1] > min_apex)) + 1
    best = None
    for a in cand:
        dh = np.min(np.linalg.norm(P[a:, None, :2] - HOOPS[None, :, :2], axis=2), axis=1)
        k = int(np.argmin(dh))
        if dh[k] < 4.0:
            if best is None or z[a] > z[best[0]]:
                best = (a, a + k)
    if best is None:
        return None
    a, near = best
    i0 = a
    while i0 > 0 and z[i0 - 1] < z[i0] and z[i0 - 1] > 6.0:
        i0 -= 1
    i1 = a
    while i1 < len(z) - 1 and z[i1] > 10.0 and i1 < near + 3:
        i1 += 1
    return (i0 + 1, i1) if i1 - i0 >= 6 else None


def fit_ballistic_ft(t, P):
    """Closed-form gravity-fixed fit; returns theta=(p0, v0) at t[0], covariance, rmse."""
    tau = t - t[0]
    A = np.column_stack([np.ones_like(tau), tau])
    Y = P.copy()
    Y[:, 2] += 0.5 * G_FT * tau ** 2
    coef, *_ = np.linalg.lstsq(A, Y, rcond=None)
    res = Y - A @ coef
    dof = max(len(t) - 2, 1)
    s2 = (res ** 2).sum(0) / dof
    AtAi = np.linalg.inv(A.T @ A)
    cov = np.zeros((6, 6))
    for j in range(3):
        cov[np.ix_([j, 3 + j], [j, 3 + j])] = s2[j] * AtAi
    theta = np.r_[coef[0], coef[1]]
    return theta, cov, float(np.sqrt(np.mean(res ** 2)))


def shot_features(t, P) -> dict | None:
    seg = segment_shot(t, P)
    if seg is None:
        return None
    i0, i1 = seg
    theta, cov, rmse = fit_ballistic_ft(t[i0:i1 + 1], P[i0:i1 + 1])
    p0, v0 = theta[:3], theta[3:]
    end = P[i1]
    hoop = HOOPS[int(np.argmin(np.linalg.norm(HOOPS[:, :2] - end[:2], axis=1)))]
    disc = v0[2] ** 2 - 2 * G_FT * (hoop[2] - p0[2])
    if disc < 0:
        return None
    tau = (v0[2] + np.sqrt(disc)) / G_FT
    Pc = p0 + v0 * tau + np.array([0, 0, -0.5 * G_FT * tau ** 2])
    Vc = v0 + np.array([0, 0, -G_FT * tau])
    sp = np.hypot(Vc[0], Vc[1])
    u = Vc[:2] / max(sp, 1e-9)
    e = Pc[:2] - hoop[:2]
    rel_xy = p0[:2] - hoop[:2]
    dist = float(np.linalg.norm(rel_xy))
    # shot angle from the hoop: 0 = straight on (down the court axis), 90 = baseline corner
    along = rel_xy[0] * np.sign(47.0 - hoop[0])
    angle = float(np.degrees(np.arctan2(abs(rel_xy[1]), max(along, 1e-6))))
    return {"shot_distance_ft": dist, "shot_angle_deg": angle,
            "entry_angle_deg": float(np.degrees(np.arctan2(-Vc[2], sp))),
            "apex_ft": float(p0[2] + max(v0[2], 0) ** 2 / (2 * G_FT)),
            "release_speed_fts": float(np.linalg.norm(v0)),
            "release_angle_deg": float(np.degrees(np.arctan2(v0[2], np.hypot(v0[0], v0[1])))),
            "release_height_ft": float(p0[2]),
            "depth_err_ft": float(e @ u), "lateral_err_ft": float(u[0] * e[1] - u[1] * e[0]),
            "entry_offset_ft": float(np.linalg.norm(e)), "fit_rmse_ft": rmse, "n_frames": int(i1 - i0 + 1)}


def load_pbp_outcomes(csv_path: str) -> dict:
    """{(game_id, EVENTNUM): (made, PLAYER1_ID)} from a stats.nba.com play-by-play CSV."""
    import csv
    out = {}
    with open(csv_path) as fh:
        for row in csv.DictReader(fh):
            typ = int(row["EVENTMSGTYPE"])
            if typ in (1, 2):
                out[(row["GAME_ID"], int(row["EVENTNUM"]))] = (int(typ == 1), int(row["PLAYER1_ID"]))
    return out


def extract_shots(game: dict, outcomes: dict) -> list[dict]:
    rows = []
    gid = game["gameid"]
    for ev in game["events"]:
        key = (gid, int(ev["eventId"]))
        if key not in outcomes:
            continue
        t, P = ball_track(ev)
        f = shot_features(t, P)
        if f is None:
            continue
        made, pid = outcomes[key]
        rows.append({"game_id": gid, "event_id": key[1], "player_id": pid, "made": made, **f})
    return rows


LOCATION = ["shot_distance_ft", "shot_distance_ft^2", "abs_angle"]
TRAJ = ["entry_angle_deg", "apex_ft", "release_speed_fts", "abs_depth_err", "abs_lateral_err"]


def design(rows, which):
    cols = []
    for r in rows:
        loc = [r["shot_distance_ft"], r["shot_distance_ft"] ** 2, abs(r["shot_angle_deg"])]
        tr = [r["entry_angle_deg"], r["apex_ft"], r["release_speed_fts"], abs(r["depth_err_ft"]), abs(r["lateral_err_ft"])]
        cols.append(loc if which == "location" else loc + tr)
    return np.asarray(cols, float)


def compare_player(rows, n_folds: int = 5, lam: float = 1.0, rng=None) -> dict:
    """Location-only vs location+trajectory for one shooter: CV AUC/Brier, DeLong, LRT."""
    from ..learning.logistic import LogisticRegression, likelihood_ratio_test
    from ..learning.metrics import brier, delong_test
    rng = np.random.default_rng(0) if rng is None else rng
    y = np.array([r["made"] for r in rows])
    X0, X1 = design(rows, "location"), design(rows, "both")
    folds = rng.permutation(len(y)) % n_folds
    p0, p1 = np.zeros(len(y)), np.zeros(len(y))
    for k in range(n_folds):
        tr, te = folds != k, folds == k
        p0[te] = LogisticRegression(lam=lam).fit(X0[tr], y[tr]).predict_proba(X0[te])
        p1[te] = LogisticRegression(lam=lam).fit(X1[tr], y[tr]).predict_proba(X1[te])
    dl = delong_test(y, p1, p0)
    m0 = LogisticRegression(lam=1e-6).fit(X0, y)
    m1 = LogisticRegression(lam=1e-6).fit(X1, y)
    G, pv = likelihood_ratio_test(m0.loglik_, m1.loglik_, X1.shape[1] - X0.shape[1])
    return {"n": int(len(y)), "fg_pct": float(y.mean()), "auc_location": dl["auc_b"], "auc_both": dl["auc_a"],
            "delong_p": dl["p"], "brier_location": brier(y, p0), "brier_both": brier(y, p1),
            "lrt_G": G, "lrt_p": pv, "coefs": m1.summary(LOCATION + TRAJ)}


# ------------------------------------------------------------- synthetic stand-in
def synthetic_sportvu_shots(n: int, rng, profile_entry=46.0, sigma_speed=0.012, sigma_az=0.9, hz=25.0,
                            z_noise_ft=0.15, xy_noise_ft=0.25):
    """SportVU-like ball tracks (25 Hz, feet, noisy) from the physics simulator,
    for testing the analysis code when the real dump is unavailable."""
    from .synthetic import ShooterProfile, sample_shot
    prof = ShooterProfile(entry_angle=profile_entry, sigma_speed=sigma_speed, sigma_azimuth_deg=sigma_az)
    rows = []
    for _ in range(n):
        gt = sample_shot(rng, prof, fps=hz)
        sel = gt.times >= 0
        hoop = HOOPS[0]
        # world (m, hoop at origin) -> SportVU (ft): court x runs from the baseline
        P = gt.ball[sel] / FT
        xyz = np.column_stack([hoop[0] + P[:, 1], hoop[1] + P[:, 0], P[:, 2]])
        xyz += rng.normal(0, [xy_noise_ft, xy_noise_ft, z_noise_ft], xyz.shape)
        f = shot_features(gt.times[sel], xyz)
        if f is not None:
            rows.append({"made": int(gt.made), **f})
    return rows
