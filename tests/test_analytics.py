"""Fast synthetic tests for hoopvision.analytics (league extraction, skill model, reliability)."""
import numpy as np
import pandas as pd

from hoopvision import constants as C
from hoopvision.analytics import reliability as R
from hoopvision.analytics.extract import GameEvents, match_shot
from hoopvision.analytics.skill import (EBMean, EBVariance, League, MakeModel, XFGTable, player_skill_table,
                                        xfg_quadrature)
from hoopvision.data.sportvu import HOOPS
from hoopvision.data.sportvu_shots import drag_refit, drag_refit_fast, event_arrays, event_arrays_all
from hoopvision.physics.drag_fit import integrate_batch

FT = 0.3048


def _drag_arc_ft(rng, dist_ft=20.0, angle=50.0, speed=None, noise=0.05, hz=25.0, lat_off=0.0):
    """A drag-ODE arc from (hoop + dist along +x court axis) toward the left hoop, in SportVU ft."""
    hoop = HOOPS[0]
    # aim roughly at the rim: solve the drag-free speed and add a drag allowance
    th = np.radians(angle)
    dz = 10.0 - 7.0
    v = speed or np.sqrt(32.174 * dist_ft ** 2 / (2 * np.cos(th) ** 2 * (dist_ft * np.tan(th) - dz))) * 1.03
    X0 = np.array([0.0, dist_ft * FT, 7.0 * FT]) + np.array([0, 0, 0])  # world: +y out from the board
    V0 = v * FT * np.array([np.sin(np.radians(lat_off)) * np.cos(th), -np.cos(th), np.sin(th)])
    ts, traj = integrate_batch(np.r_[X0, V0][None], 1.6, h=0.04)
    P = traj[:, 0, :3]
    sel = (np.arange(len(ts)) < len(ts)) & ~((P[:, 2] < C.RIM_HEIGHT - 0.3) & (traj[:, 0, 5] < 0))
    ts, P = ts[sel], P[sel]
    # world (m) -> SportVU ft: court x = hoop_x + world y, court y = hoop_y + world x
    xyz = np.column_stack([hoop[0] + P[:, 1] / FT, hoop[1] + P[:, 0] / FT, P[:, 2] / FT])
    return ts, xyz + rng.normal(0, noise, xyz.shape)


def test_event_arrays_all_matches_event_arrays():
    rng = np.random.default_rng(0)
    moments = []
    for k in range(40):
        ents = [[-1, -1, *rng.uniform(0, 50, 3)]]
        for pid in (11, 22, 33):
            if not (pid == 22 and k % 7 == 0):  # player 22 sometimes missing
                ents.append([1, pid, *rng.uniform(0, 50, 2), 0.0])
        if k == 5:
            ents.append([1, 11, 1.0, 2.0, 0.0])  # duplicate entry: last wins
        tms = 1000 + 40 * k if k != 9 else 1000 + 40 * 8  # duplicate timestamp
        moments.append([1, tms, 700 - 0.04 * k, 20.0, None, ents])
    moments.insert(3, [1, 5000, 1.0, 1.0, None, [[1, 11, 0, 0, 0]]])  # no ball
    ev = {"moments": moments[::-1]}  # out of order
    A = event_arrays_all(ev)
    for pid in (11, 22, 33):
        B = event_arrays(ev, pid, with_clock=True)
        for x, y in zip((A[0], A[1], A[2][pid], A[3]), B):
            assert np.array_equal(x, y, equal_nan=True)


def test_drag_refit_fast_equals_reference():
    rng = np.random.default_rng(1)
    t, xyz = _drag_arc_ft(rng, dist_ft=22.0)
    rec = {"arc_t": (t - t[0]).tolist(), "arc_xyz": xyz.tolist(), "hoop": HOOPS[0].tolist()}
    a, b = drag_refit_fast(rec), drag_refit(rec)
    for k in a:
        assert abs(a[k] - b[k]) < 1e-5, (k, a[k], b[k])


def test_match_shot_end_to_end():
    """A synthetic event: the shooter holds the ball, releases a drag arc; the chart row matches it."""
    rng = np.random.default_rng(2)
    t, xyz = _drag_arc_ft(rng, dist_ft=20.0, noise=0.03)
    shooter = np.array([HOOPS[0][0] + 20.0 + 0.6, HOOPS[0][1]])
    moments, clock0 = [], 600.0
    n_hold = 20
    for k in range(n_hold + len(t)):
        if k < n_hold:
            b = [shooter[0] - 0.3, shooter[1], 6.5]
        else:
            b = list(xyz[k - n_hold])
        gc = clock0 - 0.04 * k
        moments.append([2, int(1e6 + 40 * k), gc, 10.0, None,
                        [[-1, -1, *b], [1610612760, 201142, *shooter, 0.0], [1610612760, 7, 40.0, 10.0, 0.0]]])
    game = {"events": [{"eventId": 101, "moments": moments}]}
    gc_rel = clock0 - 0.04 * n_hold
    chart = {"GAME_ID": "0021500001", "GAME_EVENT_ID": "102", "PLAYER_ID": "201142", "PLAYER_NAME": "X",
             "TEAM_ID": "1610612760", "TEAM_NAME": "Thunder", "PERIOD": "2", "MINUTES_REMAINING": str(int(gc_rel // 60)),
             "SECONDS_REMAINING": str(int(gc_rel % 60)), "ACTION_TYPE": "Jump Shot", "SHOT_TYPE": "2PT Field Goal",
             "SHOT_ZONE_BASIC": "Mid-Range", "SHOT_DISTANCE": "20", "LOC_X": "0", "LOC_Y": "206",
             "SHOT_MADE_FLAG": "1", "GAME_DATE": "20151028", "HTM": "OKC", "VTM": "SAS"}
    row, arc = match_shot(GameEvents(game), chart)
    assert row["tracked"], row["reject_reason"]
    assert abs(row["drag_depth_err_ft"]) < 1.5 and abs(row["drag_lateral_err_ft"]) < 0.3
    assert 40 < row["drag_entry_angle_deg"] < 55 and arc is not None
    # wrong clock -> not matched
    chart2 = dict(chart, PERIOD="1")
    row2, _ = match_shot(GameEvents(game), chart2)
    assert not row2["tracked"]


def test_eb_variance_recovers_prior_and_shrinks():
    rng = np.random.default_rng(3)
    d0, s0 = 60.0, 0.5
    G = 400
    sig2 = d0 * s0 / rng.chisquare(d0, G)
    n = rng.integers(30, 300, G)
    s2 = np.array([rng.normal(0, np.sqrt(v), k).var(ddof=1) for v, k in zip(sig2, n)])
    eb = EBVariance.fit(s2, n - 1)
    assert abs(eb.s0sq - s0) / s0 < 0.05
    assert 25 < eb.d0 < 150
    mod, q = eb.posterior(s2, n - 1)
    # shrinkage reduces the error vs the truth
    assert np.mean((mod - sig2) ** 2) < np.mean((s2 - sig2) ** 2)
    assert np.all(q[0.05] < q[0.95])


def test_eb_mean():
    rng = np.random.default_rng(4)
    mu = rng.normal(0.1, 0.2, 300)
    se2 = rng.uniform(0.01, 0.1, 300)
    y = mu + rng.normal(0, np.sqrt(se2))
    eb = EBMean.fit(y, se2)
    assert abs(np.sqrt(eb.tau2) - 0.2) < 0.05 and abs(eb.m - 0.1) < 0.05
    pm, pv, B = eb.posterior(y, se2)
    assert np.mean((pm - mu) ** 2) < np.mean((y - mu) ** 2)


def _synthetic_shots(rng, G=60, n_range=(150, 400)):
    rows = []
    for j in range(G):
        sd_d = rng.uniform(0.35, 0.8)
        sd_l = rng.uniform(0.25, 0.5)
        bias = rng.normal(0, 0.08)
        th0 = rng.normal(47, 2)
        for _ in range(rng.integers(*n_range)):
            dist = rng.uniform(8, 27)
            d, l = rng.normal(bias, sd_d), rng.normal(0, sd_l)
            th = rng.normal(th0, 2.5)
            Td = max(0.75 - 0.39 / np.sin(np.radians(th)), 0.02)
            rho = np.hypot((d - 0.05) / Td, l / 0.36)
            p = 1 / (1 + np.exp(-(3.0 - 2.2 * rho)))
            rows.append({"player_id": j, "player": f"p{j}", "team": "T", "d": d, "l": l, "th": th,
                         "chart_dist_ft": dist, "made": int(rng.random() < p), "release_angle_deg": rng.normal(50, 2),
                         "release_height_ft": rng.normal(7.5, 0.3), "is3": int(dist > 23.7)})
    return pd.DataFrame(rows)


def test_make_model_table_and_skill():
    rng = np.random.default_rng(5)
    T = _synthetic_shots(rng, G=40, n_range=(100, 250))
    league = League.fit(T, kind="physical")
    p = league.model.predict(T.d, T.l, T.th)
    from hoopvision.learning.metrics import roc_auc
    assert roc_auc(T.made.to_numpy(), p) > 0.75
    # interpolation table vs direct quadrature
    for args in ((0.0, 0.5, 0.0, 0.35, 47.0), (0.2, 0.8, 0.0, 0.5, 44.0), (-0.1, 0.3, 0.0, 0.25, 51.0)):
        q = xfg_quadrature(league.model, *args[:4], args[4], league.sd_th_within, n=(40, 40, 12))[0]
        assert abs(league.table(*args) - q) < 0.004
    # small lateral bias enters through sd_l_eff = sqrt(sd_l^2 + mu_l^2)
    q = xfg_quadrature(league.model, 0.0, 0.5, 0.08, 0.35, 47.0, league.sd_th_within, n=(40, 40, 12))[0]
    assert abs(league.table(0.0, 0.5, 0.08, 0.35, 47.0) - q) < 0.006
    sk = player_skill_table(T, league)
    # shrunk depth sd tracks the true per-player spread; xFG decreases with depth sd
    raw = T.groupby("player_id").d.std().to_numpy()
    assert np.corrcoef(sk.sd_d, raw)[0, 1] > 0.95
    assert np.corrcoef(sk.sd_d, sk.xfg_skill)[0, 1] < -0.5
    assert np.all(sk.sd_d_lo < sk.sd_d) and np.all(sk.sd_d < sk.sd_d_hi)


def test_split_half_binomial_stabilisation():
    """FG% of players with true p ~ N(0.4, 0.05^2): K = p(1-p)/var(p) = 96."""
    rng = np.random.default_rng(6)
    G = 300
    pt = np.clip(rng.normal(0.4, 0.05, G), 0.05, 0.95)
    n = rng.integers(200, 700, G)
    pid = np.repeat(np.arange(G), n)
    made = (rng.random(len(pid)) < pt[pid]).astype(float)

    def fn(w):
        return {"fg": np.bincount(pid, w * made, G) / np.maximum(np.bincount(pid, w, G), 1)}
    cur = R.split_half_curve(pid, fn, [25, 50, 100], n_split=30, seed=0)["fg"]
    K, _ = R.fit_stabilization(cur)
    Ktrue = 0.4 * 0.6 / 0.05 ** 2
    assert 0.6 * Ktrue < K < 1.6 * Ktrue
    assert abs(R.spearman_brown(0.5, 2) - 2 / 3) < 1e-12


def test_loo_r2_and_bootstrap():
    rng = np.random.default_rng(7)
    x = rng.normal(size=200)
    y = 2 * x + rng.normal(0, 0.1, 200)
    assert R.loo_r2(x, y) > 0.99
    assert R.loo_r2(rng.normal(size=200), y) < 0.02
    bc = R.bootstrap_corr(x, y, n_boot=200, base=rng.normal(size=200))
    assert bc["lo"] < bc["r"] < bc["hi"] and bc["diff"] > 0.5


def test_half_split_and_first_n():
    df = pd.DataFrame({"player_id": [1] * 6 + [2] * 3, "game_id": [10, 10, 11, 12, 13, 13, 20, 21, 22],
                       "date": ["20151101", "20151101", "20151102", "20151103", "20151104", "20151104",
                                "20151201", "20151202", "20151203"], "event_id": range(9)})
    h = R.half_split_by_date(df)
    assert list(h) == [1, 1, 1, 2, 2, 2, 1, 1, 2]
    assert list(R.first_n_attempts(df, 2)) == [True, True, False, False, False, False, True, True, False]
