r"""Observation streams for the live analysis.

Durant SportVU arcs (real).  ``results/durant/shots.json`` stores, per tracked
shot, the ball centre at 25 Hz from the first flight frame (hand-off + 1)
until the first rim/backboard contact (frames that disagree with the
free-flight arc were cut by data/sportvu_shots.shot_record), plus a few frames
after the rim-plane crossing for clean shots.  Coordinates are converted to
metres in the hoopvision world frame, with the rim centre at (0, 0, 3.048) (only
a translation and a scale, as in sportvu_shots.drag_refit).

The REFERENCE rim-crossing time t_rim of a shot is taken from a drag-ODE batch
fit of the WHOLE stored arc.  Horizons are defined relative to it: the
prediction "h seconds before the rim" uses only observations with
t <= t_rim - h.  Frames after t_rim are never used, so post-crossing frames
(which exist only for clean makes) cannot leak the outcome.

Synthetic phone video.  Sessions / cameras / shots from hoopvision.evaluation
(tripod phone at 60 fps, drag + rim/backboard collision simulator, fast-mode
observation noise: 0.8 px x session noise scale, 1 px diameter noise,
4% dropout, 2% gross outliers, occlusion near the hands).  The camera used by
the filter is the session's CAUSALLY estimated calibration (backboard
keypoints + rim + focal prior), not the true camera.  Observations start at
the pose-detected release time and stop at the first contact with the rim or
backboard (detected from the ground truth as a > 2 cm departure from the
contact-free drag flight), mirroring the SportVU arcs.
"""
from __future__ import annotations

import json

import numpy as np

from .. import constants as C
from .dynamics import flow, rim_entry_prediction
from .estimator import gauss_newton_batch, initial_guess
from .models import Point3DModel

FT = 0.3048


# ------------------------------------------------------------------- Durant
def load_durant(path: str, min_dist_ft: float = 8.0, sigma: float = 0.03) -> list[dict]:
    rows = json.load(open(path))
    out = []
    for r in rows:
        if not r.get("tracked") or r.get("chart_dist_ft", 0) < min_dist_ft or "arc_t" not in r:
            continue
        t = np.asarray(r["arc_t"], float)
        hoop = np.asarray(r["hoop"], float)
        X = (np.asarray(r["arc_xyz"], float) - hoop) * FT + C.RIM_CENTER
        m = Point3DModel(sigma)
        s0 = initial_guess(m, t, list(X), t[0])
        s, P, res = gauss_newton_batch(m, t, list(X), s0, t[0])
        rim = rim_entry_prediction(s, P)
        if not rim.reaches:
            continue
        # residuals per axis of the full-arc drag fit (for the noise model)
        resid = np.array(res) * sigma
        out.append({
            "id": f"{r['game_id']}_{r['event_id']}", "group": r["game_id"], "made": int(r["made"]),
            "t": t, "z": X, "t_rim": float(t[0] + rim.ttr), "resid": resid,
            "ref_depth": rim.depth, "ref_lateral": rim.lateral, "ref_angle": float(np.degrees(rim.angle)),
            "ref_point": rim.point[:2].copy(),
            "loc": location_features(r["chart_x_ft"] * FT, r["chart_y_ft"] * FT, r["shot_type"].startswith("3")),
            "dist_ft": float(r["chart_dist_ft"]),
        })
    return out


def location_features(x: float, y: float, three: bool) -> np.ndarray:
    """Shot-chart baseline features: distance, distance^2, |sin(angle)|, 3-pt flag."""
    d = float(np.hypot(x, y))
    return np.array([d, d * d, abs(x) / max(d, 1e-6), float(three)])


# ---------------------------------------------------------------- synthetic
def synthetic_session_streams(sid: int, n_shots: int, seed: int, fps: float = 60.0):
    """All shots of one synthetic session: returns (estimated camera, list of shot dicts)."""
    from ..data.synthetic import sample_shot
    from ..evaluation import make_sessions, session_cameras, simulate_observations
    from ..physics.drag_fit import integrate_batch
    from ..pose.kinematics import detect_release
    rng = np.random.default_rng([seed, sid])
    sess = make_sessions(1, rng, fps)[0]
    sess.sid = sid
    cam_est = session_cameras(sess, rng, n_calib_shots=0, use_ba=False)["full"]
    shots = []
    for j in range(n_shots):
        gt = sample_shot(rng, sess.profile, fps=fps)
        uv, d, kp = simulate_observations(sess.camera, gt, rng, sess.noise_scale)
        t = gt.times
        rel = detect_release(kp, uv, np.where(np.isfinite(d), d, np.nanmedian(d)), t)
        rel = 0.0 if not np.isfinite(rel) else float(rel)
        s_rel = np.r_[gt.release_point, gt.release_velocity]
        rim = rim_entry_prediction(s_rel)
        if not rim.reaches:
            continue
        # contact-free flight at the frame times -> first contact (rim / board)
        fl = t >= 0
        tf = t[fl]
        ts_grid, traj = integrate_batch(s_rel[None], float(tf[-1]) + 0.01)
        free = np.column_stack([np.interp(tf, ts_grid, traj[:, 0, a]) for a in range(3)])
        dev = np.linalg.norm(free - gt.ball[fl], axis=1)
        bad = np.flatnonzero(dev > 0.02)
        t_contact = float(tf[bad[0]]) if len(bad) else np.inf
        sel = (t > rel + 1e-6) & (t < t_contact)
        z = np.column_stack([uv, d])[sel]
        shots.append({
            "id": f"s{sid}_{j}", "group": sid, "made": int(gt.made), "t": t[sel], "z": z,
            "t_rim": float(rim.ttr), "t_contact": t_contact, "release_state": s_rel, "release_t_est": rel,
            "loc": location_features(gt.shooter_pos[0], gt.shooter_pos[1], gt.meta["distance"] > 6.75),
            "ref_depth": rim.depth, "ref_lateral": rim.lateral, "ref_angle": float(np.degrees(rim.angle)),
            "ref_point": rim.point[:2].copy(), "swish": bool(gt.swish), "noise_scale": float(sess.noise_scale),
        })
    return sess.camera, cam_est, shots


def true_state(shot: dict, t: float) -> np.ndarray:
    """Contact-free true state of a synthetic shot at time t (release at t = 0)."""
    return flow(shot["release_state"], t, with_phi=False)[0]
