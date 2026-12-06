r"""Analyse one practice-session video end to end.

    video --(subsampled temporal median)--> background
          --(calibrate ONCE: backboard/rim [+ focal prior] or --calib JSON)--> session camera
          --(streaming segmentation)--> shot windows
          --(per window: analyze_shot(calib=session camera) + release + post-hoc entry + outcome)--> ShotRecords
          --> SQLite + HTML report

Shot windows are decoded one at a time (``video.read_window``), optionally in up
to ``workers`` processes.  Each worker opens the video and seeks to its own
window, so no frames are pickled between processes.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import time
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ..geometry.calibration import CalibrationResult
from .calib_io import SessionCalibration, calibrate_session, camera_to_dict, focal_prior_tuple
from .segment import SegmentParams, ShotWindow, segment_video
from .shots import ShotRecord, analyze_window
from .video import VideoInfo, probe, read_window, subsampled_background

MAX_WORKERS = 2


@dataclass
class SessionResult:
    session: dict
    info: VideoInfo
    calib: SessionCalibration
    windows: list[ShotWindow]
    shots: list[ShotRecord]
    seg_diagnostics: list[dict]
    timings: dict = field(default_factory=dict)
    session_id: int | None = None


def _analyze_one(args) -> ShotRecord:
    import warnings
    warnings.filterwarnings("ignore")
    path, w_index, start, stop, first_air, fps, calib = args
    frames = read_window(path, start, stop)
    return analyze_window(frames, fps, calib, w_index, start, first_air=first_air)


def analyze_windows(path: str, windows: list[ShotWindow], fps: float, calib: CalibrationResult,
                    workers: int = 1) -> list[ShotRecord]:
    jobs = [(path, w.index, w.start, w.stop, w.first_air, fps, calib) for w in windows]
    workers = max(1, min(workers, MAX_WORKERS, len(jobs)))
    if workers == 1:
        return [_analyze_one(j) for j in jobs]
    with Pool(workers) as pool:
        return pool.map(_analyze_one, jobs, chunksize=1)


def default_recorded_at(path: str) -> str:
    """Practice date-time: the file's modification time (phones write it at the end of recording)."""
    return _dt.datetime.fromtimestamp(os.path.getmtime(path)).isoformat(timespec="seconds")


def analyze_session(video: str, player: str, *, calib_json: str | None = None, focal_px: float | None = None,
                    recorded_at: str | None = None, workers: int = 1, fps: float | None = None,
                    seg_params: SegmentParams | None = None, log=print) -> SessionResult:
    t0 = time.time()
    info = probe(video, fps)
    log(f"[hoopvision] {video}: {info.width}x{info.height} @ {info.fps:.1f} fps, ~{info.n_frames} frames")
    bg = subsampled_background(video, info.n_frames)
    t_bg = time.time()
    calib = calibrate_session(bg, focal_px, calib_json)
    cam = calib.camera
    log(f"[hoopvision] calibration ({calib.source}): f = {cam.f:.0f} px, camera at "
        f"{np.round(cam.center, 2).tolist()} m, reprojection {calib.result.reproj_rmse:.2f} px, "
        f"plausible = {calib.result.plausible}")
    t_cal = time.time()
    windows, diag, n_frames = segment_video(video, bg, cam, info.fps, seg_params,
                                            progress=lambda k: log(f"[hoopvision]   segmenting frame {k}"))
    t_seg = time.time()
    log(f"[hoopvision] {len(windows)} shot attempts found in {n_frames} frames ({t_seg - t_cal:.0f} s)")
    shots = analyze_windows(video, windows, info.fps, calib.result, workers)
    t_an = time.time()
    n_ok = sum(s.ok for s in shots)
    log(f"[hoopvision] analysed {n_ok}/{len(shots)} shots ({t_an - t_seg:.0f} s)")
    session = {"player": player, "recorded_at": recorded_at or default_recorded_at(video),
               "analyzed_at": _dt.datetime.now().isoformat(timespec="seconds"),
               "video_path": str(Path(video).resolve()), "fps": info.fps, "n_frames": n_frames,
               "width": info.width, "height": info.height, "calib_source": calib.source,
               "calib_json": json.dumps(camera_to_dict(cam, calib.source, calib.result.reproj_rmse,
                                                       focal_prior_tuple(focal_px))),
               "n_shots": len(shots), "runtime_s": t_an - t0, "notes": ""}
    timings = {"background_s": t_bg - t0, "calibration_s": t_cal - t_bg, "segmentation_s": t_seg - t_cal,
               "analysis_s": t_an - t_seg, "total_s": t_an - t0,
               "analysis_per_shot_s": float(np.mean([s.runtime_s for s in shots])) if shots else np.nan}
    return SessionResult(session, info, calib, windows, shots, diag, timings)
