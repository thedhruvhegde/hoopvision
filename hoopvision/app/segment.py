r"""Find the individual shot attempts in a long, fixed-camera session video.

Idea: metric height from the apparent ball size
-----------------------------------------------
The session camera (K, R, t) is known, so a single detection gives a 3-D
position.  A ball of known diameter D imaged with diameter d px lies at camera
depth Z = f D / d, and its centre is the back-projection
X = R^T (Z K^{-1} [u, v, 1]^T - t).  The colour+motion detector's
alpha-matte moments make d nearly blur-invariant, so the depth is good to a few
percent.  Height errors are smaller still, because the tripod's viewing rays
are nearly horizontal.

A ball that is **airborne above the shooter** is then a simple test:
z > z_air (default 2.75 m).  This is above any release point of a jump shot
(about 2.2-2.6 m) and well above a dribble or a ball held at the chest.  The
size-depth estimate is
only used for this coarse test and for windowing.  The metric trajectory is
later fitted from the full sequence with gravity (``pipeline.analyze_shot``).

Algorithm
---------
1. Stream the video.  For each frame (optionally downscaled), run the
   colour+motion candidate detector (``pipeline.detect_candidates``; the
   output-identical faster ``detect.detect_candidates_fast``) against the
   SESSION background.  Keep at most ``max_cands`` candidates with their 3-D
   size estimate.
2. Airborne frames: those with a candidate at z > z_air, 1 m < Z < 40 m, and
   within ``max_rim_dist`` of the rim horizontally.
3. Group airborne frames into events, splitting at gaps > ``gap_s``.  Merge
   events less than ``merge_s`` apart: a ball that bounces high off the rim is
   the same attempt.
4. Accept an event as a shot if (a) it lasts at least ``min_dur_s`` with at least
   ``min_obs`` detections, (b) the image path over the first ``ballistic_s`` = 0.5 s (the rise,
   before any rim contact) is ballistic: a robust quadratic fit
   of v(t) has positive curvature (image-down acceleration) and a median residual
   below one ball diameter, and (c) the ball comes within ``approach_m`` of the rim
   (size-depth estimate, horizontal distance).  Check (c) rejects passes and
   tosses that are not shots.
5. Shot window: [first airborne - pre_s, last airborne + post_s], clipped so
   that windows do not overlap.  ``pre_s`` keeps the gather and release.
   ``post_s`` keeps the passage through (or away from) the rim, which the
   outcome labeller needs.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .. import constants as C
from ..geometry.camera import Camera
from .detect import detect_candidates_fast


@dataclass
class SegmentParams:
    z_air: float = 2.75
    max_rim_dist: float = 12.0
    gap_s: float = 0.25
    merge_s: float = 0.5
    min_dur_s: float = 0.25
    min_obs: int = 8
    approach_m: float = 2.5
    pre_s: float = 0.45
    post_s: float = 0.6
    max_cands: int = 3
    ballistic_s: float = 0.5


@dataclass
class FrameObs:
    """Ball candidates in one frame: pixel centres (full-resolution px), diameters, 3-D size estimates."""
    uv: np.ndarray        # (n,2)
    diam: np.ndarray      # (n,)
    score: np.ndarray     # (n,)
    X: np.ndarray         # (n,3) size-depth world points


@dataclass
class ShotWindow:
    index: int
    start: int            # first frame of the analysis window
    stop: int             # one past the last frame
    first_air: int        # first frame with the ball above z_air
    last_air: int
    n_obs: int
    min_rim_dist: float
    curvature: float      # image-v acceleration [px/s^2] (> 0 = falls downward in the image)
    meta: dict = field(default_factory=dict)


# ------------------------------------------------------------------ geometry
def size_depth_points(cam: Camera, uv: np.ndarray, diam: np.ndarray) -> np.ndarray:
    """3-D ball centres from pixel centre + apparent diameter: Z = f D / d."""
    if len(uv) == 0:
        return np.zeros((0, 3))
    Z = cam.f * C.BALL_DIAMETER / np.maximum(diam, 1e-6)
    return cam.backproject_depth(uv, Z)


def observe_frame(frame: np.ndarray, bg: np.ndarray, cam: Camera, scale: float = 1.0,
                  max_cands: int = 3) -> FrameObs:
    """Detect ball candidates (optionally at reduced resolution) and lift them to 3-D."""
    if scale != 1.0:
        size = (int(round(frame.shape[1] * scale)), int(round(frame.shape[0] * scale)))
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        bg = cv2.resize(bg, size, interpolation=cv2.INTER_AREA)
    dets = detect_candidates_fast([frame], bg)[0][:max_cands]
    uv = np.array([d.center for d in dets], float).reshape(-1, 2) / scale
    diam = np.array([d.diameter for d in dets], float) / scale
    score = np.array([d.score for d in dets], float)
    return FrameObs(uv, diam, score, size_depth_points(cam, uv, diam))


# ------------------------------------------------------------------ events
def airborne_track(obs: list[FrameObs], cam: Camera, p: SegmentParams) -> tuple[np.ndarray, np.ndarray]:
    """Per frame, the best candidate that passes the airborne test (NaN where none).

    Returns uv (T,2) and X (T,3)."""
    T = len(obs)
    uv = np.full((T, 2), np.nan)
    X = np.full((T, 3), np.nan)
    Cc = cam.center
    for k, o in enumerate(obs):
        if len(o.uv) == 0:
            continue
        Z = np.linalg.norm(o.X - Cc, axis=1)
        ok = (o.X[:, 2] > p.z_air) & (Z > 1.0) & (Z < 40.0) & (np.hypot(o.X[:, 0], o.X[:, 1]) < p.max_rim_dist)
        if ok.any():
            j = np.flatnonzero(ok)[np.argmax(o.score[ok])]
            uv[k], X[k] = o.uv[j], o.X[j]
    return uv, X


def group_runs(flag: np.ndarray, max_gap: int) -> list[tuple[int, int]]:
    """[first, last] index pairs of True runs, bridging gaps of <= max_gap frames."""
    idx = np.flatnonzero(flag)
    if len(idx) == 0:
        return []
    runs = []
    s = prev = idx[0]
    for k in idx[1:]:
        if k - prev > max_gap + 1:
            runs.append((int(s), int(prev)))
            s = k
        prev = k
    runs.append((int(s), int(prev)))
    return runs


def robust_quadratic(t: np.ndarray, y: np.ndarray, iters: int = 3) -> tuple[np.ndarray, float]:
    """Least-squares quadratic re-fitted on residuals < 2.5 MAD (returns coeffs [a2,a1,a0], median |r|)."""
    keep = np.ones(len(t), bool)
    c = np.polyfit(t, y, 2)
    for _ in range(iters):
        r = y - np.polyval(c, t)
        mad = np.median(np.abs(r[keep])) + 1e-9
        keep = np.abs(r) < 2.5 * 1.4826 * mad + 1.0
        if keep.sum() < 5:
            break
        c = np.polyfit(t[keep], y[keep], 2)
    return c, float(np.median(np.abs(y - np.polyval(c, t))))


def validate_event(first: int, last: int, uv: np.ndarray, X: np.ndarray, diam_med: float, fps: float,
                   p: SegmentParams) -> tuple[bool, dict]:
    """The ballistic and approach-to-rim tests of step 4; returns (accepted, diagnostics)."""
    k = np.arange(first, last + 1)
    ok = np.isfinite(uv[k, 0])
    info = {"n_obs": int(ok.sum()), "dur_s": (last - first + 1) / fps}
    if info["dur_s"] < p.min_dur_s or ok.sum() < p.min_obs:
        return False, {**info, "reason": "too short"}
    # ballistic test on the first `ballistic_s` only: before any rim/board contact
    kb = k[ok][k[ok] <= first + p.ballistic_s * fps]
    t = kb / fps
    c, med_r = robust_quadratic(t - t[0], uv[kb, 1])
    info["curvature"] = float(2 * c[0])
    info["resid_px"] = med_r
    info["min_rim_dist"] = float(np.min(np.hypot(X[k[ok], 0], X[k[ok], 1])))
    if c[0] <= 0:
        return False, {**info, "reason": "not ballistic (image curvature <= 0)"}
    if med_r > max(diam_med, 3.0):
        return False, {**info, "reason": "not ballistic (residual)"}
    if info["min_rim_dist"] > p.approach_m:
        return False, {**info, "reason": "does not approach the rim"}
    return True, info


def segment_observations(obs: list[FrameObs], fps: float, cam: Camera,
                         p: SegmentParams | None = None) -> tuple[list[ShotWindow], list[dict]]:
    """Steps 2-5 on precomputed per-frame observations.

    Returns the accepted windows and the diagnostics of every candidate event,
    rejected ones included."""
    p = p or SegmentParams()
    uv, X = airborne_track(obs, cam, p)
    T = len(obs)
    runs = group_runs(np.isfinite(uv[:, 0]), int(round(p.gap_s * fps)))
    merged: list[list[int]] = []
    for a, b in runs:
        if merged and a - merged[-1][1] <= p.merge_s * fps:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    diams = np.concatenate([o.diam for o in obs if len(o.diam)] or [np.array([10.0])])
    dmed = float(np.median(diams))
    shots, diag = [], []
    for a, b in merged:
        acc, info = validate_event(a, b, uv, X, dmed, fps, p)
        diag.append({"first": a, "last": b, "accepted": acc, **info})
        if acc:
            shots.append((a, b, info))
    windows = []
    for i, (a, b, info) in enumerate(shots):
        start = max(0, a - int(round(p.pre_s * fps)))
        stop = min(T, b + 1 + int(round(p.post_s * fps)))
        if windows:
            start = max(start, windows[-1].stop)
        if i + 1 < len(shots):
            stop = min(stop, shots[i + 1][0] - int(round(p.pre_s * fps)))
        windows.append(ShotWindow(i, start, stop, a, b, info["n_obs"], info["min_rim_dist"], info["curvature"],
                                  {"resid_px": info["resid_px"]}))
    return windows, diag


def segment_video(path: str, bg: np.ndarray, cam: Camera, fps: float, p: SegmentParams | None = None,
                  scale: float | None = None, progress=None) -> tuple[list[ShotWindow], list[dict], int]:
    """Streaming segmentation pass.  Returns windows, event diagnostics and the true frame count.

    `scale` defaults to 0.5 for videos wider than 1000 px.  At that scale the
    ball is still 8-15 px across, enough for the detector, and the pass is
    about 4x faster."""
    from .video import iter_frames
    p = p or SegmentParams()
    if scale is None:
        scale = 0.5 if bg.shape[1] > 1000 else 1.0
    obs = []
    for k, f in iter_frames(path):
        obs.append(observe_frame(f, bg, cam, scale, p.max_cands))
        if progress is not None and k % 500 == 0:
            progress(k)
    windows, diag = segment_observations(obs, fps, cam, p)
    return windows, diag, len(obs)
