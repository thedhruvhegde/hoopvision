r"""Experiment harness: sessions of synthetic shots, per-shot evaluation, ablations.

Two observation modes
---------------------
* ``render``: full pipeline on rendered video (calibration from pixels, ball
  detection, tracking).  Slow (~10 s/shot) -- used to validate the vision stack
  and to measure the *empirical* noise of each stage.
* ``fast``: skip pixels; observations are ground truth corrupted with the
  measured noise model of each stage (keypoints sigma_kp, ball centre sigma_px,
  diameter sigma_d, dropout near the hands, a few gross outliers).  Used for
  large-sample statistics, make/miss learning and ablations.

Ablations (proposal):
    full        : gravity-fixed RANSAC+LM, drag ODE, size cue, PnP + LM calibration
    no_drag     : pure parabola
    no_gravity  : per-frame depth from apparent size, then free 3-D quadratic fit
    no_size     : gravity only (no apparent-diameter depth cue)
    no_refine   : homography-only calibration (no LM / rim)
    no_kalman   : (render mode) best-scoring detection per frame, no gating/coasting
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import constants as C
from .data.synthetic import ShooterProfile, sample_camera, sample_shot
from .geometry.calibration import calibrate_from_backboard
from .geometry.camera import Camera
from .physics.ballistic import backproject_by_size, fit_ballistic
from .physics.drag_fit import entry_drag, fit_drag, make_probability_drag
from .physics.rim import Entry, entry_from_theta, make_probability
from .pose.kinematics import detect_release


@dataclass
class Session:
    sid: int
    camera: Camera
    profile: ShooterProfile
    noise_scale: float
    fps: float = 60.0


@dataclass
class ShotRecord:
    sid: int
    made: bool
    swish: bool
    distance: float
    true_entry: Entry
    est: dict = field(default_factory=dict)       # variant -> dict of estimates/errors


def make_sessions(n_sessions: int, rng, fps: float = 60.0) -> list[Session]:
    out = []
    for s in range(n_sessions):
        prof = ShooterProfile(name=f"S{s}", height=rng.uniform(1.75, 2.0), release_height=rng.uniform(2.15, 2.6),
                              entry_angle=rng.uniform(42, 50), sigma_speed=rng.uniform(0.008, 0.02),
                              sigma_azimuth_deg=rng.uniform(0.5, 1.4), sigma_elev_deg=rng.uniform(0.6, 1.4))
        # one camera per session (a tripod placement); shooter spot varies per shot
        cam = sample_camera(rng, shooter_pos=np.array([0.0, 4.5, 0.0]))
        out.append(Session(s, cam, prof, rng.uniform(0.7, 1.5), fps))
    return out


def simulate_observations(cam: Camera, gt, rng, noise: float = 1.0, sigma_px=0.8, sigma_d=1.0,
                          sigma_kp_pose=3.0, p_drop=0.04, p_outlier=0.02):
    """Ground-truth projections corrupted by the stage noise model (fast mode)."""
    uv, Z = cam.project(gt.ball, return_depth=True)
    d = cam.f * C.BALL_DIAMETER / Z
    T = len(uv)
    uv_o = uv + rng.normal(0, sigma_px * noise, uv.shape)
    d_o = d + rng.normal(0, sigma_d * noise, T)
    drop = rng.random(T) < p_drop
    # occlusion by the hands around the set point
    near = np.abs(np.arange(T) - gt.release_index) < 6
    drop |= near & (rng.random(T) < 0.5)
    out = rng.random(T) < p_outlier
    uv_o[out] += rng.normal(0, 40, (out.sum(), 2))
    inview = (uv[:, 0] > 0) & (uv[:, 0] < cam.width) & (uv[:, 1] > 0) & (uv[:, 1] < cam.height) & (Z > 0)
    uv_o[drop | ~inview] = np.nan
    d_o[drop | ~inview] = np.nan
    kp = cam.project(gt.skeleton.reshape(-1, 3)).reshape(T, 17, 2) + rng.normal(0, sigma_kp_pose * noise, (T, 17, 2))
    return uv_o, d_o, kp


def focal_prior_for(cam: Camera, rng, rel_sigma: float = 0.03):
    """Simulated metadata focal length: truth perturbed by rel_sigma, reported with that sigma."""
    mu = cam.f * (1 + rng.normal(0, rel_sigma))
    return (mu, rel_sigma * mu)


def calibrate_from_noisy_keypoints(cam: Camera, rng, sigma_kp=0.7, refine=True, n_rim=60, sigma_rim=0.7,
                                   focal_prior=None):
    kp = cam.project(C.backboard_keypoints_world()) + rng.normal(0, sigma_kp, (8, 2))
    rim = None
    if refine and n_rim:  # rim-tube centre-line edge points
        P = C.rim_points_world(n_rim)
        P[:, :2] *= C.RIM_EDGE_RADIUS / C.RIM_RADIUS
        rim = cam.project(P) + rng.normal(0, sigma_rim, (n_rim, 2))
    return calibrate_from_backboard(kp, (cam.width, cam.height), rim_edge_pts=rim, use_refinement=refine,
                                    focal_prior=focal_prior)


def free_quadratic_from_size(cam, uv, diam, t):
    """Ablation 'no gravity prior': back-project with Z = f D / d, then fit an
    unconstrained 3-D quadratic X(t) = a + b t + c t^2 per axis by least squares."""
    X = backproject_by_size(cam, uv, diam)
    tau = t - t[0]
    A = np.column_stack([np.ones_like(tau), tau, tau ** 2])
    coef = np.linalg.lstsq(A, X, rcond=None)[0]           # (3 coeffs, 3 axes)
    p0, v0, half_a = coef
    return p0, v0, 2 * half_a


def entry_from_quadratic(p0, v0, a) -> Entry:
    """Rim crossing of X(tau) = p0 + v0 tau + a tau^2/2 (any acceleration)."""
    h = C.RIM_HEIGHT
    A2, B, Cc = 0.5 * a[2], v0[2], p0[2] - h
    if abs(A2) < 1e-9 or B * B - 4 * A2 * Cc < 0:
        return Entry(False)
    r = np.sort(np.roots([A2, B, Cc]).real)
    tau = r[-1] if A2 < 0 else r[0]
    if tau <= 0:
        return Entry(False)
    P = p0 + v0 * tau + 0.5 * a * tau ** 2
    V = v0 + a * tau
    sp = np.hypot(V[0], V[1])
    e = P[:2]
    u = V[:2] / max(sp, 1e-9)
    return Entry(True, tau, P, V, float(np.degrees(np.arctan2(-V[2], sp))), float(np.linalg.norm(V)),
                 float(np.linalg.norm(e)), float(e @ u), float(u[0] * e[1] - u[1] * e[0]), np.nan)


def choose_cutoff_fast(cam, uv, t, rel, horizon, min_frames=10):
    """Online cutoff (see pipeline.choose_cutoff), parabola-only for speed."""
    flight = np.flatnonzero((t > rel + 1e-6) & np.all(np.isfinite(uv), axis=1))
    if len(flight) < min_frames:
        return None
    cut = t[flight[min_frames - 1]]
    for k in flight[min_frames - 1::2]:
        sel = flight[flight <= k]
        try:
            fit = fit_ballistic(cam, uv[sel], t[sel], None, use_size=False, robust=False)
        except (ValueError, np.linalg.LinAlgError):
            continue
        ent = entry_from_theta(fit.theta, with_clearance=False)
        if ent.reaches_rim and fit.t_ref + ent.tau - t[k] < horizon:
            break
        cut = t[k]
    return cut


def session_cameras(session: Session, rng, n_calib_shots: int = 6, use_ba: bool = True) -> dict:
    """Cameras for one session, all estimated causally (before the evaluated shots):
        full      : backboard keypoints + rim + focal prior, LM (two-fold ambiguity resolved)
        no_refine : homography decomposition only (f from H; no LM, no rim, no prior)
        ba        : `full` refined by session bundle adjustment on the first
                    n_calib_shots complete flights (gravity as calibration target)
    """
    from .geometry.bundle import ShotObs, bundle_adjust_session
    cam = session.camera
    fp = focal_prior_for(cam, rng)
    kp = cam.project(C.backboard_keypoints_world()) + rng.normal(0, 0.7, (8, 2))
    P = C.rim_points_world(60)
    P[:, :2] *= C.RIM_EDGE_RADIUS / C.RIM_RADIUS
    rim = cam.project(P) + rng.normal(0, 0.7, (60, 2))
    full = calibrate_from_backboard(kp, (cam.width, cam.height), rim_edge_pts=rim, focal_prior=fp).camera
    noref = calibrate_from_backboard(kp, (cam.width, cam.height), use_refinement=False).camera
    out = {"full": full, "no_refine": noref, "ba": full}
    if use_ba and n_calib_shots:
        shots = []
        for _ in range(n_calib_shots):
            gt = sample_shot(rng, session.profile, fps=session.fps)
            uv, d, kps = simulate_observations(cam, gt, rng, session.noise_scale)
            rel = detect_release(kps, uv, np.where(np.isfinite(d), d, np.nanmedian(d)), gt.times)
            rel = 0.0 if not np.isfinite(rel) else rel
            sel = (gt.times > rel + 1e-6) & np.all(np.isfinite(uv), axis=1)
            ze = full.project(np.array([[0, 0, C.RIM_HEIGHT - 0.5]]))  # stop once the ball falls well below the rim
            sel &= ~((uv[:, 1] > ze[0, 1]) & (gt.times > rel + 0.3))
            if sel.sum() < 10:
                continue
            try:
                f = fit_ballistic(full, uv[sel], gt.times[sel], d[sel], rng=rng)
                dr = fit_drag(full, uv[sel], gt.times[sel], d[sel], theta0=f.theta, t_ref=f.t_ref, inliers=f.inliers)
            except (ValueError, np.linalg.LinAlgError, RuntimeError):
                continue
            m = f.inliers
            shots.append(ShotObs(uv[sel][m], gt.times[sel][m], d[sel][m], dr.theta, f.t_ref))
        if shots:
            out["ba"] = bundle_adjust_session(full, kp, C.backboard_keypoints_world(), shots, rim, focal_prior=fp).camera
    return out


VARIANT_CAMERA = {"full": "full", "no_drag": "full", "no_gravity": "full", "no_size": "full",
                  "no_refine": "no_refine", "full_ba": "ba"}


def evaluate_shot(session: Session, rng, cams: dict,
                  variants=("full", "full_ba", "no_drag", "no_gravity", "no_size", "no_refine"),
                  horizon: float = 0.2, n_mc: int = 600) -> ShotRecord:
    gt = sample_shot(rng, session.profile, fps=session.fps)
    cam = session.camera
    true_entry, _ = entry_drag(np.r_[gt.release_point, gt.release_velocity])
    rec = ShotRecord(session.sid, gt.made, gt.swish, gt.meta["distance"], true_entry)
    uv, d, kp = simulate_observations(cam, gt, rng, session.noise_scale)
    t = gt.times
    rel = detect_release(kp, uv, np.where(np.isfinite(d), d, np.nanmedian(d)), t)
    if not np.isfinite(rel):
        rel = 0.0
    rec.est["release_err_ms"] = 1000 * rel
    cut = choose_cutoff_fast(cams["full"], uv, t, rel, horizon)
    if cut is None:
        return rec
    rec.est["cutoff_before_rim_s"] = float(true_entry.tau - cut)
    sel = (t > rel + 1e-6) & (t <= cut) & np.all(np.isfinite(uv), axis=1)
    flight_gt = (t > 0) & (t < true_entry.tau)

    for v in variants:
        c = cams[VARIANT_CAMERA[v]]
        try:
            extra = {}
            if v == "no_gravity":
                ok = sel & np.isfinite(d) & (d > 0)
                p0, v0, a = free_quadratic_from_size(c, uv[ok], d[ok], t[ok])
                ent = entry_from_quadratic(p0, v0, a)
                tau = t[flight_gt] - t[ok][0]
                Xh = p0 + np.outer(tau, v0) + 0.5 * np.outer(tau ** 2, a)
                pm = float(ent.reaches_rim and ent.offset < C.RIM_RADIUS - C.BALL_RADIUS)
                extra["g_est"] = float(np.linalg.norm(a))
                rel_pt = p0
            else:
                use_size = v != "no_size"
                fit = fit_ballistic(c, uv[sel], t[sel], d[sel] if use_size else None, use_size=use_size, rng=rng)
                rel_pt = fit.position(rel)[0]
                if v != "no_drag":
                    dr = fit_drag(c, uv[sel], t[sel], d[sel] if use_size else None, theta0=fit.theta,
                                  t_ref=fit.t_ref, inliers=fit.inliers)
                    ent, Jent = entry_drag(dr.theta)
                    pm = make_probability_drag(dr.theta, dr.cov, n=n_mc, rng=rng)
                    Xh = dr.position(t[flight_gt])
                    if ent.reaches_rim:
                        S = Jent @ dr.cov @ Jent.T
                        extra["entry_sd_cm"] = float(100 * np.sqrt(S[0, 0] + S[1, 1]))
                        extra["angle_sd_deg"] = float(np.degrees(np.sqrt(S[2, 2])))
                else:
                    ent = entry_from_theta(fit.theta)
                    pm = make_probability(fit.theta, fit.cov, n=min(n_mc, 300), rng=rng)
                    Xh = fit.position(t[flight_gt])
            err3 = 100 * np.linalg.norm(Xh - gt.ball[flight_gt], axis=1)
            r = {"pos_err_cm_med": float(np.median(err3)), "pos_err_cm_rim": float(err3[-1]),
                 "reaches": bool(ent.reaches_rim), "p_make": float(pm),
                 "shot_distance": float(np.hypot(rel_pt[0], rel_pt[1])), **extra}
            if ent.reaches_rim and true_entry.reaches_rim:
                r.update({"angle_err": ent.angle_deg - true_entry.angle_deg,
                          "offset_err_cm": 100 * (ent.offset - true_entry.offset),
                          "entry_pt_err_cm": 100 * float(np.linalg.norm(ent.point[:2] - true_entry.point[:2])),
                          "feats": ent.as_features()})
            rec.est[v] = r
        except Exception as ex:  # keep the run going; failures are counted
            rec.est[v] = {"error": repr(ex)}
    return rec
