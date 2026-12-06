"""Run the unchanged ``pipeline.analyze_shot`` with a learned detector and learned 2-D pose."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..pipeline import ShotAnalysis, analyze_shot
from ..pose.kinematics import shooting_side, shot_kinematics
from .detector import LearnedDetector, best_ball
from .pose import PoseEstimator, shooter_keypoints


@dataclass
class LearnedShot:
    analysis: ShotAnalysis
    keypoints: np.ndarray | None        # (T,17,2) shooter keypoints from the pose net (NaN = missing)
    kp_conf: np.ndarray | None          # (T,17)
    pose_coverage: float                # fraction of frames with a shooter found
    side: str | None = None             # shooting side "r"/"l"
    kinematics: dict = field(default_factory=dict)  # shot_kinematics() at the release time
    release_source: str = "pose"        # "pose" or "pose-free"


def _as_detector(detector):
    if detector is None or not isinstance(detector, str):
        return detector
    return LearnedDetector(detector)


def _as_pose(pose):
    if pose is None or not isinstance(pose, str):
        return pose
    return PoseEstimator(pose)


def analyze_shot_learned(frames, fps: float, detector="finetuned", pose="pose", **kw) -> LearnedShot:
    """``analyze_shot`` with learned components.

    detector : LearnedDetector, a registered model name, or None (classical colour detector)
    pose     : PoseEstimator, a registered name, or None (pose-free release estimate)
    **kw     : passed to ``analyze_shot`` (calib=, horizon=, use_drag=, rng=)

    The shooter is the person nearest the top-scoring ball box in each frame (from `detector`,
    or from the classical detector's best candidate when detector is None).  If no release is
    found from the keypoints, ``analyze_shot`` falls back to its pose-free estimate; this is
    reported in ``release_source``.
    """
    det, est = _as_detector(detector), _as_pose(pose)
    kps = conf = None
    cover = 0.0
    if isinstance(det, LearnedDetector):
        det.cache = {}
    try:
        if est is not None:
            if isinstance(det, LearnedDetector):
                ball = np.array([best_ball(det.detect_all(f)) for f in frames])
            else:
                from ..vision.ball_detector import ColorBallDetector
                cd = ColorBallDetector()
                ball = np.array([best_ball(cd(f)) for f in frames])
            kps, conf, boxes = shooter_keypoints(frames, est, ball)
            cover = float(np.mean(np.isfinite(boxes[:, 0])))
        res = analyze_shot(frames, fps, keypoints_2d=kps if cover > 0 else None, detector=det, **kw)
    finally:
        if isinstance(det, LearnedDetector):
            det.cache = None
    out = LearnedShot(res, kps, conf, cover)
    if kps is not None and cover > 0:
        from ..pose.kinematics import detect_release
        uv, d = res.track_uv, res.track_diam
        rel = detect_release(kps, uv, np.where(np.isfinite(d), d, np.nanmedian(d)), res.times)
        out.release_source = "pose" if np.isfinite(rel) else "pose-free"
        out.side = shooting_side(kps, uv)
        try:
            out.kinematics = shot_kinematics(kps, res.times, res.release_time, out.side)
        except ValueError:  # all-NaN angles
            out.kinematics = {}
    else:
        out.release_source = "pose-free"
    return out
