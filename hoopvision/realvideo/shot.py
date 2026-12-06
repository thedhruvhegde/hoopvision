r"""Per-shot analysis of a real clip with every intermediate kept (for checks and figures).

This mirrors ``hoopvision.app.shots.analyze_window`` step by step (same core
calls, same order, same seeds) but returns the track, candidates and fitted
models instead of only a DB row, and adds the real-data sanity checks:

* free-acceleration fit (``physics.ballistic.fit_free_acceleration``) on the
  pre-rim flight: |a| and its angle from the world vertical.  Pixels alone fix
  the trajectory only up to a scale about the camera centre (which scales a);
  the apparent ball size supplies the scale, so |a| ~ 9.8 m/s^2 tests the size
  cue + focal length + frame rate jointly, and the direction tests R.
* scale ratio: median (gravity-fixed trajectory depth) / (size depth f D / d).
  Gravity sets the trajectory's scale independently of the board; a ratio of
  1 says board/rim calibration, ball size and gravity agree.
* reprojection RMSE of the gravity-fixed drag fit.
"""
from __future__ import annotations

import numpy as np

from .. import constants as C
from ..app.detect import detect_candidates_fast
from ..app.shots import ShotRecord, _fill_entry, _fill_release, _label, view_angle, MIN_VIEW_ANGLE
from ..physics.ballistic import fit_free_acceleration
from ..physics.release import estimate_release, model_positions
from ..pipeline import analyze_flight, choose_cutoff, track_ball
from ..vision.backboard import median_background


def first_airborne(cam, uv, diam, times, z_air=2.75, run=3):
    ok = np.flatnonzero(np.all(np.isfinite(uv), 1) & np.isfinite(diam) & (diam > 0))
    if not len(ok):
        return None
    X = cam.backproject_depth(uv[ok], cam.f * C.BALL_DIAMETER / diam[ok])
    hi = X[:, 2] > z_air
    for j in range(len(ok) - run + 1):
        if hi[j:j + run].all():
            return int(ok[j])
    return None


def suppress_static(cands, radius=4.0, min_frames=5):
    """Drop candidates that sit (within `radius` px) at a location occupied in >= min_frames frames
    of the window: the ball held/dribbled by a standing shooter, red court markings that flicker
    through the motion mask, etc.  An airborne ball never revisits a pixel."""
    pts = [(k, i, d.center) for k, c in enumerate(cands) for i, d in enumerate(c)]
    if not pts:
        return cands
    P = np.array([p[2] for p in pts])
    K = np.array([p[0] for p in pts])
    out = [list(c) for c in cands]
    bad = set()
    for j, (k, i, c) in enumerate(pts):
        near = np.linalg.norm(P - c, axis=1) < radius
        if len(np.unique(K[near])) >= min_frames:
            bad.add((k, i))
    return [[d for i, d in enumerate(c) if (k, i) not in bad] for k, c in enumerate(out)]


def flight_candidates(cands, k_end, radius=4.0, min_frames=5, cam=None, min_height=1.0):
    """Candidates used for TRACKING the shot: static ones suppressed, nothing after frame k_end
    (the approximate rim arrival; afterwards the rebound would be a second ballistic arc that the
    tracker can prefer).  The raw candidates are still used for the make/miss passage test."""
    c = suppress_static(cands, radius, min_frames)
    if cam is not None:   # a ball rolling/bouncing on the floor (size-depth height < min_height) is not the shot
        def high(d):
            X = cam.backproject_depth(d.center[None], np.array([cam.f * C.BALL_DIAMETER / d.diameter]))[0]
            return X[2] >= min_height
        c = [[d for d in cc if high(d)] for cc in c]
    return [cc if k <= k_end else [] for k, cc in enumerate(c)]


def analyze_real_shot(frames, fps, calib, detector, *, bg=None, start_frame=0, shot_index=0, rng_seed=None,
                      t_air_frame=None, track_until=None, pose=None):
    cam = calib.camera
    rng = np.random.default_rng(shot_index if rng_seed is None else rng_seed)
    out = {"ok": False}
    bgw = median_background(frames) if bg is None else bg
    cands = detect_candidates_fast(frames, bgw, detector)
    tc = flight_candidates(cands, len(frames) if track_until is None else track_until, cam=cam)
    uv, diam, _ = track_ball(tc, fps)
    times = np.arange(len(frames)) / fps
    out.update(uv=uv, diam=diam, cands=cands, times=times, bg=bgw)
    k_air = first_airborne(cam, uv, diam, times) if t_air_frame is None else t_air_frame
    if k_air is None:
        out["error"] = "ball never seen above 2.75 m"
        return out
    t_air = times[k_air]
    out["t_air"] = t_air
    rec = ShotRecord(shot_index, start_frame, start_frame + len(frames))
    fitp, _, entp, _ = analyze_flight(cam, uv, diam, times, t_air - 0.5 / fps, cutoff_time=t_air + 0.45,
                                      use_drag=False, n_mc=10, rng=rng)
    if fitp is None:
        out["error"] = "too few tracked flight frames"
        return out
    t_cross = float(fitp.t_ref + entp.tau) if entp is not None and entp.reaches_rim else np.nan
    t_end = t_cross - 0.06 if np.isfinite(t_cross) else times[-1]
    _, dragA, _, _ = analyze_flight(cam, uv, diam, times, t_air - 0.5 / fps, cutoff_time=t_end, n_mc=10, rng=rng)
    thA, trA = (dragA.theta, dragA.t_ref) if dragA is not None else (fitp.theta, fitp.t_ref)
    rel = estimate_release(cam, uv, diam, times, thA, trA, t_air)
    cut = choose_cutoff(cam, uv, diam, times, rel, 0.2)
    fit1, drag1, ent1, p1 = analyze_flight(cam, uv, diam, times, rel, cutoff_time=cut, rng=rng)
    fit2, drag2, ent2, _ = analyze_flight(cam, uv, diam, times, rel, cutoff_time=t_end, n_mc=10, rng=rng)
    if fit2 is None:
        out["error"] = "post-hoc fit failed"
        return out
    theta, t_ref = (drag2.theta, drag2.t_ref) if drag2 is not None else (fit2.theta, fit2.t_ref)
    rel2 = estimate_release(cam, uv, diam, times, theta, t_ref, min(rel + 3.0 / fps, t_air))
    _fill_release(rec, theta, t_ref, rel2, start_frame, fps)
    _fill_entry(rec, ent2)
    if ent1 is not None:
        rec.p_make = float(p1)
        rec.pred_lead_s = float(t_cross - cut) if np.isfinite(t_cross) else np.nan
        if ent1.reaches_rim:
            rec.pred_entry_angle, rec.pred_depth_err, rec.pred_lateral_err = (
                ent1.angle_deg, ent1.depth_err, ent1.lateral_err)
    rec.reproj_rmse = float(drag2.reproj_rmse if drag2 is not None else fit2.reproj_rmse)
    rec.view_angle = view_angle(cam, np.array([rec.release_x, rec.release_y]))
    t_post = float(t_ref + ent2.tau) if ent2.reaches_rim else t_cross
    lab = _label(cam, uv, diam, cands, times, theta, t_ref, ent2, t_post,
                 geometry_reliable=rec.view_angle >= MIN_VIEW_ANGLE)
    rec.outcome, rec.outcome_conf, rec.outcome_method = lab.outcome, lab.confidence, lab.method
    rec.details["outcome"] = lab.details
    rec.n_tracked = int(np.isfinite(uv[:, 0]).sum())
    rec.ok = True
    # ------------------------------------------------- release from 2-D pose (optional)
    pose_out = {}
    if pose is not None:
        try:
            pose_out = pose_release(frames, times, cam, theta, t_ref, t_air, pose, fps)
        except Exception as ex:  # optional stage: never fails the shot
            pose_out = {"error": f"{type(ex).__name__}: {ex}"}
        if np.isfinite(pose_out.get("t_release", np.nan)):
            from ..physics.release import propagate_drag
            Xr, Vr = propagate_drag(theta, t_ref, [pose_out["t_release"]])
            Xr, Vr = Xr[0], Vr[0]
            pose_out.update(release_height=float(Xr[2]), release_speed=float(np.linalg.norm(Vr)),
                            release_angle=float(np.degrees(np.arctan2(Vr[2], np.hypot(Vr[0], Vr[1])))),
                            release_xy=Xr[:2].tolist(),
                            shot_distance=float(np.hypot(*(Xr[:2] - C.RIM_CENTER[:2]))))
    # ---------------------------------------------------------------- checks
    sel = (times > rel2 + 1.5 / fps) & (times <= t_end) & np.all(np.isfinite(uv), 1) & np.isfinite(diam)
    if drag2 is not None and sel.sum() >= 4:
        # robust: drop frames the drag fit rejects as outliers (> 3 px)
        e = np.linalg.norm(cam.project(model_positions(theta, t_ref, times[sel])) - uv[sel], axis=1)
        s2 = np.flatnonzero(sel)[e < max(3.0, 3 * np.median(e))]
    else:
        s2 = np.flatnonzero(sel)
    chk = {"n_free": int(len(s2))}
    if len(s2) >= 6:
        p0, v0, a = fit_free_acceleration(cam, uv[s2], times[s2], diam[s2])
        chk["g_free"] = float(np.linalg.norm(a))
        chk["a_free"] = a.tolist()
        chk["a_tilt_deg"] = float(np.degrees(np.arccos(np.clip(-a[2] / max(np.linalg.norm(a), 1e-9), -1, 1))))
        Zfit = cam.to_camera(model_positions(theta, t_ref, times[s2]))[:, 2]
        Zsize = cam.f * C.BALL_DIAMETER / diam[s2]
        chk["scale_ratio"] = float(np.median(Zfit / Zsize))
        chk["flight_span_s"] = float(times[s2[-1]] - times[s2[0]])
    out.update(ok=True, rec=rec, rel=rel2, rel_first=rel, cut=cut, t_cross=t_cross, t_end=t_end, t_post=t_post,
               theta=theta, t_ref=t_ref, fit_pre=fit1, drag_pre=drag1, ent_pre=ent1, p_pre=p1,
               drag_post=drag2, ent_post=ent2, label=lab, checks=chk, fit_idx=s2, pose=pose_out)
    return out


def pose_release(frames, times, cam, theta, t_ref, t_air, estimator, fps, back_s=0.7, fwd_s=0.15):
    """Release time from 2-D pose (YOLOv8-pose, hoopvision.learned) + the fitted flight model.

    The ball is usually NOT detected in the hands (it merges with skin/arms and the dark
    background), so the core hand-off test ``pose.kinematics.detect_release`` is fed the
    flight model extrapolated BACKWARD (drag ODE, exact) instead of observed ball positions:
    after release the wrist separates from the ball; before it the hand carries the ball,
    which stays within ~1 ball diameter of the back-extrapolated arc (the hand-off is C1).
    """
    from ..learned.pose import shooter_keypoints
    from ..physics.release import propagate_drag
    from ..pose.kinematics import detect_release
    k0 = int(max(0, np.searchsorted(times, t_air - back_s)))
    k1 = int(min(len(frames), np.searchsorted(times, t_air + fwd_s) + 1))
    tt = times[k0:k1]
    X, _ = propagate_drag(theta, t_ref, tt)
    uvp = cam.project(X)
    dp = cam.f * C.BALL_DIAMETER / cam.to_camera(X)[:, 2]
    kps, kconf, boxes = shooter_keypoints(frames[k0:k1], estimator, uvp)
    t_rel = detect_release(kps, uvp, dp, tt)
    return {"t_release": float(t_rel), "k0": k0, "kps": kps, "uv_pred": uvp, "n_frames": int(k1 - k0),
            "wrist_found": int(np.isfinite(kps[:, 9:11, 0]).any(axis=1).sum()), "boxes": boxes}
