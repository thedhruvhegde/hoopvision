r"""Per-shot analysis inside one segmented window, with the session calibration.

The core ``pipeline.analyze_shot`` assumes a 2-D pose for the release time.
Without pose it starts the flight at the FIRST TRACKED frame, which is in the
shooter's hands.  RANSAC protects the fit, but the release metrics (height,
speed, angle) are then extrapolated to the wrong instant (we measured -50 to
-140 ms, i.e. 30-90 cm of release-height error).  This module therefore runs the
same core stages itself, with the session camera, and anchors the flight on
frames that segmentation proved airborne:

1. Detection + Kalman tracking in the window: ``median_background``,
   ``detect_candidates`` (fast, identical variant) and ``track_ball``.
2. Airborne-only fit.  Fit the ballistic model, then the drag ODE, on frames
   after ``first_air`` (ball above 2.75 m, surely released) up to just before the
   rim, t_cross - 0.06 s.
3. Release time without pose (``estimate_release``).  Extrapolate that model
   backward.  The hand-off is C1, so the deviation grows quadratically before
   release, and the root of sqrt(residual) vs t gives a sub-frame release time.
4. Pre-rim prediction (the core's online rule): ``choose_cutoff`` freezes the
   estimate ~0.2 s before the rim, and ``analyze_flight`` gives the pre-rim entry and
   Monte-Carlo P(make).  These are stored as ``p_make`` / ``pred_*``.
5. Post-hoc fit on everything observed between the release and t_cross - 0.06 s,
   then a second release pass (stage 3) with this better-anchored model.  Training
   feedback should use all the evidence, so its entry angle, depth/lateral
   error and apex are the shot's metrics.  The release state is the drag
   ODE propagated to the release time.  The core ``DragFit.states`` only
   integrates FORWARD from t_ref (for t < t_ref it silently returns the state at
   t_ref), so ``propagate_drag`` integrates RK4 with a negative step.
6. Make/miss label from the video (``outcome.label_outcome``).  The rim-plane
   geometry is demoted when the shot travels nearly along the line of sight
   (``view_angle`` < 25 deg).

Without ``first_air`` (no segmentation hint) ``pipeline.analyze_shot`` is used
for stage 1, and its first-tracked-frame release is used as the anchor.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np

from .. import constants as C
from ..geometry.calibration import CalibrationResult
from ..geometry.camera import Camera
from ..physics.dynamics import rk4_step
from ..pipeline import analyze_flight, analyze_shot, choose_cutoff, track_ball
from .detect import detect_candidates_fast
from ..vision.backboard import median_background
from .outcome import OutcomeLabel, label_outcome
from .zones import court_zone

MIN_VIEW_ANGLE = 25.0  # below this the rim-plane geometry is not trusted for the make/miss label


@dataclass
class ShotRecord:
    """Everything stored per shot (one DB row).  Lengths in m, angles in deg, times in s."""
    shot_index: int
    start_frame: int
    stop_frame: int
    ok: bool = False
    error: str = ""
    release_frame: float = np.nan        # fractional frame index in the session video
    release_time: float = np.nan         # seconds from the start of the video
    release_x: float = np.nan            # floor location of the shot = release point (x, y)
    release_y: float = np.nan
    release_height: float = np.nan
    release_speed: float = np.nan
    release_angle: float = np.nan
    shot_distance: float = np.nan        # horizontal release-to-rim distance
    zone: str = ""
    apex: float = np.nan
    entry_angle: float = np.nan
    entry_speed: float = np.nan
    depth_err: float = np.nan            # + long / - short
    lateral_err: float = np.nan          # + left / - right (shooter's view)
    entry_offset: float = np.nan
    reaches_rim: bool = False
    p_make: float = np.nan               # pre-rim prediction (frozen ~0.2 s before the rim)
    pred_lead_s: float = np.nan          # how far ahead of the rim the prediction was frozen
    pred_entry_angle: float = np.nan
    pred_depth_err: float = np.nan
    pred_lateral_err: float = np.nan
    outcome: str = "unknown"             # made / missed / unknown (from video)
    outcome_conf: float = 0.0
    outcome_method: str = ""
    reproj_rmse: float = np.nan
    n_tracked: int = 0
    view_angle: float = np.nan           # angle between shot direction and line of sight [deg]
    runtime_s: float = np.nan
    details: dict = field(default_factory=dict)

    def as_row(self) -> dict:
        d = asdict(self)
        d.pop("details")
        return d


# ----------------------------------------------------------------- release
from ..physics.release import estimate_release, model_positions, propagate_drag  # noqa: E402,F401


# ----------------------------------------------------------------- per shot
def track_window(frames: list[np.ndarray], fps: float):
    """Core detection + tracking inside a window (the first stages of ``analyze_shot``)."""
    bg = median_background(frames)
    cands = detect_candidates_fast(frames, bg)
    uv, diam, _ = track_ball(cands, fps)
    return uv, diam, cands


def _crossing(theta, t_ref, ent) -> float:
    return float(t_ref + ent.tau) if ent is not None and ent.reaches_rim else np.nan


def analyze_window(frames: list[np.ndarray], fps: float, calib: CalibrationResult, shot_index: int,
                   start_frame: int, first_air: int | None = None, rng=None) -> ShotRecord:
    """Analyse one shot window; never raises (failures become ``ok=False`` records).

    ``first_air`` is the session frame where segmentation first saw the ball
    above z_air.  With it, the flight is anchored on surely-airborne frames
    (see module docstring).  Without it, we fall back to ``pipeline.analyze_shot``
    with the first-tracked-frame release.
    """
    t0 = time.time()
    rec = ShotRecord(shot_index, start_frame, start_frame + len(frames))
    rng = np.random.default_rng(shot_index) if rng is None else rng
    cam = calib.camera
    try:
        if first_air is None:
            A = analyze_shot(frames, fps, calib=calib, horizon=0.2, rng=rng)
            uv, diam, cands, times = A.track_uv, A.track_diam, A.raw_candidates, A.times
            t_air = A.release_time
        else:
            uv, diam, cands = track_window(frames, fps)
            times = np.arange(len(frames)) / fps
            t_air = (first_air - start_frame) / fps
        rec.n_tracked = int(np.isfinite(uv[:, 0]).sum())
        # (a) airborne-only fit -> rim time -> release by residual growth
        fitp, _, entp, _ = analyze_flight(cam, uv, diam, times, t_air - 0.5 / fps,
                                          cutoff_time=t_air + 0.45, use_drag=False, n_mc=10, rng=rng)
        if fitp is None:
            rec.error = "too few tracked flight frames"
            return _finish(rec, t0)
        t_cross = _crossing(fitp.theta, fitp.t_ref, entp)
        t_end = t_cross - 0.06 if np.isfinite(t_cross) else times[-1]
        _, dragA, _, _ = analyze_flight(cam, uv, diam, times, t_air - 0.5 / fps, cutoff_time=t_end,
                                        n_mc=10, rng=rng)
        thA, trA = (dragA.theta, dragA.t_ref) if dragA is not None else (fitp.theta, fitp.t_ref)
        rel = estimate_release(cam, uv, diam, times, thA, trA, t_air)
        # (b) pre-rim prediction, frozen ~0.2 s before the rim (online rule of the core pipeline)
        cut = choose_cutoff(cam, uv, diam, times, rel, 0.2)
        fit1, drag1, ent1, p1 = analyze_flight(cam, uv, diam, times, rel, cutoff_time=cut, rng=rng)
        if ent1 is not None:
            rec.p_make = float(p1)
            rec.pred_lead_s = float(t_cross - cut) if np.isfinite(t_cross) else np.nan
            if ent1.reaches_rim:
                rec.pred_entry_angle, rec.pred_depth_err, rec.pred_lateral_err = (
                    ent1.angle_deg, ent1.depth_err, ent1.lateral_err)
        # (c) post-hoc fit on everything observed before the rim
        fit2, drag2, ent2, _ = analyze_flight(cam, uv, diam, times, rel, cutoff_time=t_end, n_mc=10, rng=rng)
        if fit2 is None:
            rec.error = "post-hoc fit failed"
            return _finish(rec, t0)
        theta, t_ref = (drag2.theta, drag2.t_ref) if drag2 is not None else (fit2.theta, fit2.t_ref)
        # (c') second release pass with the post-hoc model: it now includes the frames right
        # after the first estimate, so the backward extrapolation is only a few frames long
        rel2 = estimate_release(cam, uv, diam, times, theta, t_ref, min(rel + 3.0 / fps, t_air))
        rec.details["release_passes_s"] = [float(rel), float(rel2)]
        rel = rel2
        _fill_release(rec, theta, t_ref, rel, start_frame, fps)
        _fill_entry(rec, ent2)
        rec.reproj_rmse = float(drag2.reproj_rmse if drag2 is not None else fit2.reproj_rmse)
        rec.view_angle = view_angle(cam, np.array([rec.release_x, rec.release_y]))
        # (d) make/miss from the video
        t_post = _crossing(theta, t_ref, ent2)
        if not np.isfinite(t_post):
            t_post = t_cross
        lab = _label(cam, uv, diam, cands, times, theta, t_ref, ent2, t_post,
                     geometry_reliable=rec.view_angle >= MIN_VIEW_ANGLE)
        rec.outcome, rec.outcome_conf, rec.outcome_method = lab.outcome, lab.confidence, lab.method
        rec.details["outcome"] = lab.details
        rec.ok = True
    except Exception as ex:  # one bad shot must not abort a session
        rec.error = f"{type(ex).__name__}: {ex}"
    return _finish(rec, t0)


def _finish(rec: ShotRecord, t0: float) -> ShotRecord:
    rec.runtime_s = time.time() - t0
    return rec


def _fill_release(rec: ShotRecord, theta, t_ref, rel, start_frame, fps) -> None:
    X, V = propagate_drag(theta, t_ref, [rel])
    X, V = X[0], V[0]
    rec.release_time = float(start_frame / fps + rel)
    rec.release_frame = float(start_frame + rel * fps)
    rec.release_x, rec.release_y, rec.release_height = map(float, X)
    rec.release_speed = float(np.linalg.norm(V))
    rec.release_angle = float(np.degrees(np.arctan2(V[2], np.hypot(V[0], V[1]))))
    rec.shot_distance = float(np.hypot(*(X[:2] - C.RIM_CENTER[:2])))
    rec.zone = court_zone(X[0], X[1])


def _fill_entry(rec: ShotRecord, ent) -> None:
    rec.apex = float(ent.apex_height)
    rec.reaches_rim = bool(ent.reaches_rim)
    if ent.reaches_rim:
        rec.entry_angle, rec.entry_speed = ent.angle_deg, ent.speed
        rec.depth_err, rec.lateral_err, rec.entry_offset = ent.depth_err, ent.lateral_err, ent.offset


def view_angle(cam: Camera, release_xy: np.ndarray) -> float:
    """Angle [deg] between the horizontal shot direction and the camera's horizontal line of sight
    to the rim.  0 = the shot travels straight along the line of sight, where image motion carries
    almost no depth information and only the apparent-size cue constrains the shot depth."""
    u = C.RIM_CENTER[:2] - release_xy
    d = C.RIM_CENTER[:2] - cam.center[:2]
    c = abs(u @ d) / max(np.linalg.norm(u) * np.linalg.norm(d), 1e-9)
    return float(np.degrees(np.arccos(np.clip(c, 0, 1))))


def size_depth_scale(cam: Camera, uv, diam, times, theta, t_ref, t0: float, t1: float) -> float:
    """Median ratio (fitted-trajectory depth) / (size depth f D / d) over tracked frames in [t0, t1]."""
    k = np.flatnonzero(np.isfinite(uv[:, 0]) & np.isfinite(diam) & (times >= t0) & (times <= t1))
    if len(k) < 3:
        return 1.0
    Zfit = cam.to_camera(model_positions(theta, t_ref, times[k]))[:, 2]
    Zsize = cam.f * C.BALL_DIAMETER / diam[k]
    return float(np.clip(np.median(Zfit / Zsize), 0.8, 1.25))


def _label(cam, uv, diam, cands, times, theta, t_ref, ent, t_post, geometry_reliable=True) -> OutcomeLabel:
    if not np.isfinite(t_post):
        return label_outcome(cam, ent, None, times, cands, None, np.nan, geometry_reliable)
    uv0 = cam.project(propagate_drag(theta, t_ref, [t_post - 0.12])[0])[0]
    scale = size_depth_scale(cam, uv, diam, times, theta, t_ref, t_post - 0.4, t_post - 0.06)
    return label_outcome(cam, ent, t_post, times, cands, uv0, float(np.nanmedian(diam)), geometry_reliable, scale)
