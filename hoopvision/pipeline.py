r"""End-to-end single-camera shot analysis.

    frames --(temporal median)--> background
           --(backboard keypoints, rim edges)--> calibrated camera (K, R, t)
           --(ball detector + motion mask)--> candidates per frame
           --(Kalman CA + gating + RTS)--> ball track (u, v, d)
           --(pose -> release time)--> flight segment
           --(RANSAC + LM ballistic / drag fit, gravity-fixed)--> metric 3-D trajectory + covariance
           --(rim-plane analysis, Monte-Carlo)--> entry angle / offset / speed, P(make)

Online prediction: the estimate is recomputed as frames arrive and frozen at
the last frame where the predicted time-to-rim exceeds `horizon` seconds, so
the reported make/miss is a genuine *prediction* made before the ball reaches
the rim.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import constants as C
from .geometry.calibration import CalibrationResult, calibrate_from_backboard
from .geometry.camera import Camera
from .geometry.conics import project_circle
from .physics.ballistic import BallisticFit, fit_ballistic
from .physics.drag_fit import DragFit, entry_drag, fit_drag, make_probability_drag
from .physics.rim import Entry, entry_from_theta, make_probability
from .pose.kinematics import detect_release
from .tracking.kalman import BallKalman
from .vision.backboard import detect_backboard, median_background, rim_edge_points
from .vision.ball_detector import ColorBallDetector


class CalibrationError(RuntimeError):
    """The backboard was not found reliably; the video cannot be metrically calibrated."""


@dataclass
class ShotAnalysis:
    calib: CalibrationResult | None
    track_uv: np.ndarray            # (T,2) NaN where missing
    track_diam: np.ndarray          # (T,)
    times: np.ndarray
    release_time: float
    fit: BallisticFit | None
    drag: DragFit | None
    entry: Entry | None
    p_make: float
    cutoff_time: float
    features: dict = field(default_factory=dict)
    raw_candidates: list = field(default_factory=list)


# ---------------------------------------------------------------- calibration
def calibrate_video(frames: list[np.ndarray], use_rim: bool = True, refine: bool = True,
                    keypoints: np.ndarray | None = None, focal_prior=None,
                    rim_band_px: float = 2.0, n_fallback_frames: int = 4) -> tuple[CalibrationResult, np.ndarray]:
    """Backboard keypoints -> calibration; optionally add rim edge pixels.

    Keypoints are detected on the temporal-median background (moving players and
    the ball removed, noise reduced by ~sqrt(#frames)).  Verify-and-retry: if
    that detection fails, or its calibration is implausible, the detector is
    also run on `n_fallback_frames` evenly spaced single frames (useful when the
    phone moved slightly and the median is smeared) and the keypoint sets are
    tried in order of decreasing edge support (the detector's own verification
    score) until one gives a plausible calibration.

    `focal_prior = (f_mu, f_sigma)` in pixels, e.g. from
    hoopvision.calib_tools.focal_prior_from_metadata(video_path).

    Rim edges are selected by their geometric distance (< rim_band_px) to the rim
    predicted by the keypoint-only camera, which rejects net strings and board
    edges.  The rim-refined camera is accepted only if it does not degrade the
    keypoint fit (RMSE ratio < 1.5) and moves f by less than 3 standard
    deviations of the keypoint-only estimate -- a cheap consistency test.
    """
    from .geometry.conics import distance_to_projected_circle
    bg = median_background(frames)
    H, W = bg.shape[:2]

    def detections():
        """Candidate keypoint sets, lazily, best first (fallbacks only computed if needed)."""
        if keypoints is not None:
            yield keypoints
            return
        first_error = None
        try:
            yield detect_backboard(bg)
        except RuntimeError as ex:
            first_error = ex
        more = []
        if n_fallback_frames > 0 and len(frames) > 1:
            for k in np.unique(np.linspace(0, len(frames) - 1, n_fallback_frames).round().astype(int)):
                try:
                    kp_k, dbg = detect_backboard(frames[k], return_debug=True)
                    more.append((dbg["score"], kp_k))
                except RuntimeError:
                    continue
        if not more and first_error is not None:
            raise first_error
        for _, kp_k in sorted(more, key=lambda m: -m[0]):
            yield kp_k

    cal, kp, last = None, None, None
    for kp_c in detections():
        try:
            c = calibrate_from_backboard(kp_c, (W, H), use_refinement=refine, focal_prior=focal_prior)
        except (np.linalg.LinAlgError, ValueError) as ex:
            last = ex
            continue
        if c.plausible:
            cal, kp = c, kp_c
            break
        last = CalibrationError(f"implausible calibration: centre {c.camera.center.round(2)}, "
                                f"rmse {c.reproj_rmse:.2f}px")
    if cal is None:
        raise last if isinstance(last, CalibrationError) else CalibrationError(f"calibration failed: {last!r}")
    if use_rim and refine:
        cam = cal.camera
        Cimg = project_circle(cam.K, cam.R, cam.t, C.RIM_CENTER, C.RIM_EDGE_RADIUS)
        pts = rim_edge_points(bg, Cimg, band=6.0)
        if len(pts):
            pts = pts[distance_to_projected_circle(cam, C.RIM_CENTER, C.RIM_EDGE_RADIUS, pts) < rim_band_px]
        if len(pts) > 30:
            cal_r = calibrate_from_backboard(kp, (W, H), rim_edge_pts=pts, focal_prior=focal_prior)
            sd_f = np.sqrt(cal.covariance[6, 6]) if np.isfinite(cal.covariance[6, 6]) else 0.02 * cam.f
            if (cal_r.plausible and cal_r.reproj_rmse < 1.5 * cal.reproj_rmse + 0.2
                    and abs(cal_r.camera.f - cam.f) < 3 * max(sd_f, 0.005 * cam.f)):
                cal = cal_r
    return cal, bg


# ---------------------------------------------------------------- detection
def detect_candidates(frames, bg, detector=None, motion_thr: float = 25.0):
    """Per-frame ball candidates: colour/shape detector gated by a motion mask
    |I - B| > thr (the floor is ball-coloured but static)."""
    det = detector or ColorBallDetector()
    out = []
    kernel = np.ones((5, 5), np.uint8)
    for f in frames:
        d = cv2.absdiff(f, bg)  # |I - B| per channel, then max over channels (bit-identical, ~10x faster)
        diff = cv2.dilate((cv2.max(cv2.max(d[..., 0], d[..., 1]), d[..., 2]) > motion_thr).astype(np.uint8), kernel) > 0
        out.append(det(f, roi_mask=diff, background=bg) if isinstance(det, ColorBallDetector) else det(f, roi_mask=diff))
    return out


def track_ball(cands, fps: float, sigma_px: float = 1.5, q: float = 2e6):
    T = len(cands)
    Z = [np.array([d.center for d in c]) if len(c) else np.zeros((0, 2)) for c in cands]
    kf = BallKalman(1 / fps, q=q, sigma_px=sigma_px)
    res = kf.run_multi(Z, max_coast=6)
    uv = np.full((T, 2), np.nan)
    diam = np.full(T, np.nan)
    blur = np.full(T, np.nan)
    for k in range(T):
        if res.used[k]:
            d = cands[k][res.meas_index[k]]
            uv[k], diam[k], blur[k] = d.center, d.diameter, d.blur_len
    return uv, diam, res


# ---------------------------------------------------------------- analysis
def analyze_flight(cam: Camera, uv, diam, times, release_time, *, cutoff_time=None, use_drag=True,
                   use_size=True, n_mc=1000, rng=None):
    """Fit the flight segment [release + 1 frame, cutoff]."""
    dt = np.median(np.diff(times))
    sel = (times > release_time + 0.5 * dt) & np.all(np.isfinite(uv), axis=1)
    if cutoff_time is not None:
        sel &= times <= cutoff_time
    if sel.sum() < 6:
        return None, None, None, np.nan
    d = diam[sel] if use_size else None
    fit = fit_ballistic(cam, uv[sel], times[sel], d, use_size=use_size, rng=rng)
    if use_drag:
        drag = fit_drag(cam, uv[sel], times[sel], d, theta0=fit.theta, t_ref=fit.t_ref,
                        inliers=fit.inliers)  # inlier mask is already relative to the selected frames
        ent, _ = entry_drag(drag.theta)
        p = make_probability_drag(drag.theta, drag.cov, n=n_mc, rng=rng)
        return fit, drag, ent, p
    ent = entry_from_theta(fit.theta)
    p = make_probability(fit.theta, fit.cov, n=min(n_mc, 400), rng=rng)
    return fit, None, ent, p


def choose_cutoff(cam, uv, diam, times, release_time, horizon=0.20, min_frames=10, use_drag=True):
    """Online rule: walk forward through the flight; stop at the last frame where
    the current estimate predicts >= `horizon` seconds until the rim crossing."""
    dt = np.median(np.diff(times))
    flight = np.flatnonzero((times > release_time + 0.5 * dt) & np.all(np.isfinite(uv), axis=1))
    if len(flight) < min_frames:
        return times[flight[-1]] if len(flight) else np.nan
    cut = times[flight[min_frames - 1]]
    for k in flight[min_frames - 1::3]:
        fit, drag, ent, _ = analyze_flight(cam, uv, diam, times, release_time, cutoff_time=times[k],
                                           use_drag=False, n_mc=10)
        if ent is None or not ent.reaches_rim:
            cut = times[k]
            continue
        t_cross = fit.t_ref + ent.tau
        if t_cross - times[k] < horizon:
            break
        cut = times[k]
    return cut


def release_without_pose(cam: Camera, uv, diam, times, z_air: float = 2.75) -> float:
    """Release time without pose.  (1) t_air = first frame of a run of >= 3 frames whose
    size-based height (Z = fD/d back-projection) exceeds z_air -- surely airborne;
    (2) fit the drag model on frames after t_air; (3) the backward-extrapolation
    residual grows quadratically before release, so its sqrt is linear in t with
    root at the release (physics.release.estimate_release)."""
    from .physics.release import estimate_release
    ok = np.flatnonzero(np.all(np.isfinite(uv), axis=1) & np.isfinite(diam) & (diam > 0))
    if len(ok) == 0:
        return 0.0
    X = cam.backproject_depth(uv[ok], cam.f * C.BALL_DIAMETER / diam[ok])
    high = X[:, 2] > z_air
    t_air = None
    for j in range(len(ok) - 2):
        if high[j] and high[j + 1] and high[j + 2]:
            t_air = float(times[ok[j]])
            break
    if t_air is None:
        return float(times[ok[0]])
    try:
        _, drag, _, _ = analyze_flight(cam, uv, diam, times, t_air - 1e-6, use_drag=True, n_mc=10)
    except (ValueError, np.linalg.LinAlgError, RuntimeError):
        drag = None
    if drag is None:
        return t_air
    return estimate_release(cam, uv, diam, times, drag.theta, drag.t_ref, t_air)


def analyze_shot(frames, fps, keypoints_2d=None, *, calib: CalibrationResult | None = None,
                 horizon: float | None = 0.2, use_drag=True, rng=None, detector=None) -> ShotAnalysis:
    T = len(frames)
    times = np.arange(T) / fps
    if calib is None:
        calib, bg = calibrate_video(frames)
    else:
        bg = median_background(frames)
    cam = calib.camera
    cands = detect_candidates(frames, bg, detector)
    uv, diam, _ = track_ball(cands, fps)
    if keypoints_2d is not None:
        rel = detect_release(keypoints_2d, uv, np.where(np.isfinite(diam), diam, np.nanmedian(diam)), times)
    else:
        rel = np.nan
    if not np.isfinite(rel):  # no pose available: pose-free release estimate
        rel = release_without_pose(cam, uv, diam, times)
    cutoff = choose_cutoff(cam, uv, diam, times, rel, horizon) if horizon is not None else None
    fit, drag, ent, p = analyze_flight(cam, uv, diam, times, rel, cutoff_time=cutoff, use_drag=use_drag, rng=rng)
    feats = ent.as_features() if ent is not None else {}
    if fit is not None:
        # release state: the fitted parabola extrapolated back to the release instant
        Xr, Vr = fit.position(rel)[0], fit.velocity(rel)[0]
        feats.update({"release_speed": float(np.linalg.norm(Vr)),
                      "release_angle": float(np.degrees(np.arctan2(Vr[2], np.hypot(Vr[0], Vr[1])))),
                      "release_height": float(Xr[2]), "p_make_physics": p})
    return ShotAnalysis(calib, uv, diam, times, rel, fit, drag, ent, p,
                        cutoff if cutoff is not None else times[-1], feats, cands)
