r"""Ball detection: a classical colour/shape baseline and a learned-detector wrapper.

Classical detector
------------------
1. HSV threshold for basketball orange, morphological opening.
2. Connected components; for each blob compute image moments
       m_pq = sum x^p y^q ,   mu = (m10, m01)/m00 ,
       Sigma = [[mu20, mu11], [mu11, mu02]] / m00   (central 2nd moments).
3. A uniform disc of radius r has Sigma = (r^2 / 4) I.  Motion blur convolves
   the ball's alpha matte with a segment of length L along u, and for
   normalised non-negative functions the second moments of a convolution ADD:
   Sigma(f * g) = Sigma(f) + Sigma(g).  The segment contributes (L^2/12) u u^T,
   so  lambda_min(Sigma) = r^2/4  is *blur invariant*:
        d_hat = 4 sqrt(lambda_min) ,
        L_hat = sqrt(12 (lambda_max - lambda_min))   (blur length -> speed).
   This holds for ALPHA-WEIGHTED moments, not for a thresholded mask.  With
   the static background B known (temporal median) and the ball colour c, each
   pixel is the blend I = alpha c + (1 - alpha) B, so alpha is recovered by
   linear unmixing (least squares over the 3 colour channels):
        alpha = (I - B) . (c - B) / |c - B|^2 .
   The blur length gives an independent image-speed measurement
   |w| = L / t_exposure that can be fused into the tracker.
4. Score = fill ratio x eccentricity plausibility; rim pixels (also orange) are
   rejected because a thin ring has a low fill ratio.

Learned detector
----------------
`YoloBallDetector` wraps an Ultralytics YOLO model fine-tuned on
{ball, rim, backboard} (see scripts/train_detector.py).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Detection:
    box: np.ndarray       # x0, y0, x1, y1
    center: np.ndarray    # sub-pixel centroid
    diameter: float       # blur-invariant diameter estimate [px]
    blur_len: float       # motion-blur length [px]
    blur_dir: float       # radians
    score: float
    label: str = "ball"


def blob_moments(mask: np.ndarray, weights: np.ndarray | None = None):
    ys, xs = np.nonzero(mask)
    w = np.ones(len(xs)) if weights is None else weights[ys, xs]
    m00 = w.sum()
    cx, cy = (w * xs).sum() / m00, (w * ys).sum() / m00
    dx, dy = xs - cx, ys - cy
    S = np.array([[(w * dx * dx).sum(), (w * dx * dy).sum()],
                  [(w * dx * dy).sum(), (w * dy * dy).sum()]]) / m00
    # a pixel is a unit square: add its own variance 1/12 per axis (Sheppard's correction cancels)
    return m00, np.array([cx, cy]), S


def shape_from_moments(S: np.ndarray):
    lam, V = np.linalg.eigh(S)
    lam = np.maximum(lam, 1e-9)
    d = 4 * np.sqrt(lam[0])
    L = np.sqrt(max(12 * (lam[1] - lam[0]), 0.0))
    return d, L, float(np.arctan2(V[1, 1], V[0, 1]))


def alpha_matte(patch: np.ndarray, bg: np.ndarray, ball_bgr: np.ndarray) -> np.ndarray:
    """Per-pixel ball coverage by linear colour unmixing against the background."""
    I, B = patch.astype(float), bg.astype(float)
    dc = ball_bgr.astype(float)[None, None, :] - B
    den = np.maximum(np.sum(dc * dc, axis=2), 100.0)
    return np.clip(np.sum((I - B) * dc, axis=2) / den, 0.0, 1.0)


class ColorBallDetector:
    def __init__(self, hsv_lo=(5, 110, 70), hsv_hi=(22, 255, 255), min_area=12, max_area=40000,
                 min_fill=0.55):
        self.lo, self.hi = np.array(hsv_lo), np.array(hsv_hi)
        self.min_area, self.max_area, self.min_fill = min_area, max_area, min_fill

    def mask(self, bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, self.lo, self.hi)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return m > 0

    def __call__(self, bgr: np.ndarray, roi_mask: np.ndarray | None = None,
                 background: np.ndarray | None = None) -> list[Detection]:
        m = self.mask(bgr)
        if roi_mask is not None:
            m &= roi_mask
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
        dets = []
        for i in range(1, n):
            x, y, w, h, a = stats[i]
            if not (self.min_area <= a <= self.max_area):
                continue
            blob = lab[y:y + h, x:x + w] == i
            m00, c, S = blob_moments(blob)
            d, L, ang = shape_from_moments(S)
            if background is not None:  # alpha-weighted moments: exact blur decomposition
                pad = int(np.ceil(0.6 * d + L)) + 2
                x0, y0 = max(x - pad, 0), max(y - pad, 0)
                x1, y1 = min(x + w + pad, bgr.shape[1]), min(y + h + pad, bgr.shape[0])
                core = cv2.erode(blob.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                src = bgr[y:y + h, x:x + w][core] if core.any() else bgr[y:y + h, x:x + w][blob]
                ball_col = np.median(src.reshape(-1, 3), axis=0)
                A = alpha_matte(bgr[y0:y1, x0:x1], background[y0:y1, x0:x1], ball_col)
                near = cv2.dilate((lab[y0:y1, x0:x1] == i).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                A = A * near
                if A.sum() > 3:
                    _, c_a, S_a = blob_moments(A > 0, weights=A)
                    d, L, ang = shape_from_moments(S_a)
                    c = c_a + [x0 - x, y0 - y]
            # fill ratio: blob area vs. area of the (blurred) stadium shape d x (d + L)
            expected = np.pi * d * d / 4 + d * L
            fill = a / max(expected, 1e-9)
            if fill < self.min_fill or d < 3:
                continue
            ecc_pen = np.exp(-max(L / max(d, 1e-9) - 3.0, 0))
            score = float(np.clip(fill, 0, 1) * ecc_pen)
            cx, cy = c[0] + x, c[1] + y
            r = d / 2
            # blur extends the footprint only along its direction phi
            ex, ey = r + 0.5 * L * abs(np.cos(ang)), r + 0.5 * L * abs(np.sin(ang))
            dets.append(Detection(np.array([cx - ex, cy - ey, cx + ex, cy + ey]),
                                  np.array([cx, cy]), float(d), float(L), ang, score))
        dets.sort(key=lambda dd: -dd.score)
        return dets


class YoloBallDetector:
    """Thin wrapper; requires `pip install ultralytics` and fine-tuned weights."""

    def __init__(self, weights: str, conf: float = 0.15, imgsz: int = 1280):
        from ultralytics import YOLO  # noqa: optional dependency
        self.model, self.conf, self.imgsz = YOLO(weights), conf, imgsz

    def __call__(self, bgr: np.ndarray, roi_mask=None) -> list[Detection]:
        r = self.model.predict(bgr, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
        out = []
        for b, s, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
            name = r.names[int(c)]
            ctr = 0.5 * (b[:2] + b[2:])
            d = float(min(b[2] - b[0], b[3] - b[1]))  # short side is blur invariant
            out.append(Detection(b, ctr, d, float(max(b[2] - b[0], b[3] - b[1]) - d), 0.0, float(s), name))
        return out
