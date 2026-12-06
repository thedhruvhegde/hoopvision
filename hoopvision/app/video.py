r"""Streaming access to long session videos (never the whole video in RAM).

A 20-minute 1080p session holds 72 000 frames, about 450 GB as raw BGR, so the
app touches frames in only three bounded ways:

* ``iter_frames`` streams frames one at a time (segmentation pass).
* ``subsampled_background`` keeps N evenly spaced frames (default 61, about
  170 MB at 1080p) and takes their per-pixel temporal median.  The median
  removes anything that covers a pixel in fewer than half of the samples.  The
  shooter moves between spots and the ball is airborne only briefly, so for a
  practice session the result is the empty court.  We use ``grab()`` for the
  skipped frames, which demuxes but does not convert to BGR.
* ``read_window`` decodes one shot window [start, end).  It is about 3 s, so
  a few hundred MB at most.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from ..vision.backboard import median_background


@dataclass(frozen=True)
class VideoInfo:
    path: str
    fps: float
    n_frames: int
    width: int
    height: int

    @property
    def duration(self) -> float:
        return self.n_frames / self.fps


def _open(path: str | Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {path}")
    return cap


def probe(path: str | Path, fps_override: float | None = None) -> VideoInfo:
    """Container metadata.  The frame count of some containers is approximate.
    Callers that need it exactly use the count from the streaming pass."""
    cap = _open(path)
    fps = fps_override or cap.get(cv2.CAP_PROP_FPS) or 30.0
    info = VideoInfo(str(path), float(fps), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                     int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return info


def iter_frames(path: str | Path, start: int = 0, stop: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (index, BGR frame) sequentially.  Seeks once to `start`."""
    cap = _open(path)
    try:
        if start > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        k = start
        while stop is None or k < stop:
            ok, f = cap.read()
            if not ok:
                break
            yield k, f
            k += 1
    finally:
        cap.release()


def read_window(path: str | Path, start: int, stop: int) -> list[np.ndarray]:
    """Frames [start, stop).  OpenCV's FFmpeg backend seeks to the previous
    keyframe and decodes forward, so the index is exact for constant-frame-rate
    files.  The tests check this against sequential reading."""
    return [f for _, f in iter_frames(path, start, stop)]


def subsampled_background(path: str | Path, n_frames: int, n_samples: int = 61) -> np.ndarray:
    """Temporal median of `n_samples` evenly spaced frames, read in one sequential pass."""
    want = set(np.unique(np.linspace(0, max(n_frames - 1, 0), n_samples).round().astype(int)).tolist())
    cap = _open(path)
    keep: list[np.ndarray] = []
    try:
        k = 0
        last = max(want)
        while k <= last:
            if k in want:
                ok, f = cap.read()
                if not ok:
                    break
                keep.append(f)
            elif not cap.grab():
                break
            k += 1
    finally:
        cap.release()
    if not keep:
        raise RuntimeError(f"no frames could be read from {path}")
    return median_background(keep, step=1)
