r"""Faster, output-identical replacement for ``pipeline.detect_candidates``.

The core computes the motion mask as
``np.abs(f.astype(int16) - bg.astype(int16)).max(axis=2) > thr``.  That makes
two int16 copies and a slow strided reduction, about 25 ms per 720p frame,
which dominated per-shot runtime.  ``cv2.absdiff`` on uint8 gives the same
|f - bg| exactly (no overflow: the result is in [0, 255]).  The channel max is
then two ``cv2.max`` calls.  Results are bit-identical; ``tests/test_app.py``
checks this against the core function.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..vision.ball_detector import ColorBallDetector

_KERNEL = np.ones((5, 5), np.uint8)


def motion_mask(frame: np.ndarray, bg: np.ndarray, thr: float = 25.0) -> np.ndarray:
    d = cv2.absdiff(frame, bg)
    m = cv2.max(cv2.max(d[..., 0], d[..., 1]), d[..., 2])
    return cv2.dilate((m > thr).astype(np.uint8), _KERNEL) > 0


def detect_candidates_fast(frames, bg, detector: ColorBallDetector | None = None, motion_thr: float = 25.0):
    det = detector or ColorBallDetector()
    return [det(f, roi_mask=motion_mask(f, bg, motion_thr), background=bg) for f in frames]
