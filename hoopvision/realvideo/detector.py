r"""Ball detector tuned for the third-party outdoor clips (subclass, no core edits).

The core ``ColorBallDetector`` looks for saturated basketball ORANGE
(H 5-22, S >= 110).  In these clips the ball is a worn brown/maroon outdoor ball
in harsh sunlight: measured on clip A at the apex, H ~ 140-170 (OpenCV's 0-180
scale, i.e. red-magenta), S ~ 25-55, V ~ 70-130.  It is, however, always much
DARKER and redder than the sky/backboard it flies against, and moving.

Mask = moving (|I - B| > thr, applied by the caller as roi_mask)
       AND reddish hue  (H <= h_lo_max  or  H >= h_hi_min)
       AND S >= s_min  AND  V <= v_max.
Everything downstream (alpha-matte moments, blur-invariant diameter, fill-ratio
score) is the core implementation.  ``min_area`` / ``max_area`` bound the blob
area for the expected 8-30 px ball diameter at 960x540.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..vision.ball_detector import ColorBallDetector


class DarkRedBallDetector(ColorBallDetector):
    def __init__(self, h_lo_max=25, h_hi_min=125, s_min=18, v_max=190, v_min=25, min_area=20, max_area=1500,
                 min_fill=0.5, open_px=3, close_px=3, min_diam=6.0):
        super().__init__(min_area=min_area, max_area=max_area, min_fill=min_fill)
        self.h_lo_max, self.h_hi_min, self.s_min, self.v_max, self.v_min = h_lo_max, h_hi_min, s_min, v_max, v_min
        self.open_px, self.close_px = open_px, close_px
        self.min_diam = min_diam

    def __call__(self, bgr, roi_mask=None, background=None):
        return [d for d in super().__call__(bgr, roi_mask, background) if d.diameter >= self.min_diam]

    def mask(self, bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        m = ((h <= self.h_lo_max) | (h >= self.h_hi_min)) & (s >= self.s_min) & (v <= self.v_max) & (v >= self.v_min)
        m = m.astype(np.uint8)
        if self.close_px:
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((self.close_px, self.close_px), np.uint8))
        if self.open_px:
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((self.open_px, self.open_px), np.uint8))
        return m > 0


def install_app_detector(**kw) -> None:
    """Make the session app (segmentation + per-shot tracking) use this detector.

    ``hoopvision.app.detect.detect_candidates_fast`` instantiates the module-level
    name ``ColorBallDetector`` when no detector is passed; rebinding that name is
    a runtime patch only (no file is edited).  Worker processes started with
    ``fork`` inherit it."""
    from ..app import detect as _d

    class _Configured(DarkRedBallDetector):
        def __init__(self):
            super().__init__(**kw)
    _d.ColorBallDetector = _Configured
