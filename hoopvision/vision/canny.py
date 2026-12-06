r"""Canny edge detector (Canny 1986), implemented from scratch.

1. Smooth with a Gaussian G_sigma (noise suppression; sets the edge scale).
2. Gradient by Sobel:  |grad I| = sqrt(I_x^2 + I_y^2),  phi = atan2(I_y, I_x).
3. Non-maximum suppression: keep a pixel only if its magnitude is a local
   maximum ALONG the gradient direction.  Rather than quantising phi to 4
   directions, we linearly interpolate the magnitude at the two sub-pixel
   positions p +- (cos phi, sin phi) (more accurate, isotropic).
4. Hysteresis: strong edges (> T_high) are kept, weak edges (T_low..T_high)
   are kept iff 8-connected to a strong edge.  Implemented as connected-
   component labelling of the weak-or-strong mask, keeping components that
   contain at least one strong pixel -- equivalent to the usual flood fill.

Noise-adaptive thresholds.  If the image noise is i.i.d. Gaussian, the two
gradient components at a flat pixel are zero-mean Gaussians with a common
std s, so the magnitude M is Rayleigh(s):  P(M > m) = exp(-m^2 / (2 s^2)).
Most pixels are flat, so s is estimated robustly from the median magnitude,
median(M) = s sqrt(2 ln 2).  For a per-pixel false-alarm rate alpha the
threshold is  T(alpha) = s sqrt(2 ln(1/alpha)) ; we use alpha_high = 1e-6
(T ~ 5.3 s) and alpha_low = 1e-2 (T ~ 3.0 s).

Sub-pixel edge localisation: fitting a parabola through the magnitudes at
-1, 0, +1 along the gradient gives the peak offset
        delta = (m_- - m_+) / (2 (m_- - 2 m_0 + m_+)) .
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .filters import gaussian_blur, sobel


def _bilinear(img, x, y):
    h, w = img.shape
    x = np.clip(x, 0, w - 1.001)
    y = np.clip(y, 0, h - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    return ((1 - fx) * (1 - fy) * img[y0, x0] + fx * (1 - fy) * img[y0, x0 + 1]
            + (1 - fx) * fy * img[y0 + 1, x0] + fx * fy * img[y0 + 1, x0 + 1])


def canny(img: np.ndarray, sigma: float = 1.4, low: float | None = None, high: float | None = None,
          return_all: bool = False, subpixel: bool = False):
    """Return a boolean edge map (and optionally magnitude, direction, sub-pixel points).

    Thresholds default to the Rayleigh noise model (see module docstring).
    """
    I = img.astype(float)
    if I.ndim == 3:
        I = I @ np.array([0.114, 0.587, 0.299])  # BGR -> luminance
    S = gaussian_blur(I, sigma)
    gx, gy = sobel(S)
    mag = np.hypot(gx, gy)
    phi = np.arctan2(gy, gx)
    h, w = mag.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    c, s = np.cos(phi), np.sin(phi)
    m_plus = _bilinear(mag, xx + c, yy + s)
    m_minus = _bilinear(mag, xx - c, yy - s)
    nms = (mag >= m_plus) & (mag > m_minus) & (mag > 1e-6)
    s_noise = max(float(np.median(mag)) / np.sqrt(2 * np.log(2)), 1e-6)
    if high is None:
        high = s_noise * np.sqrt(2 * np.log(1e6))
    if low is None:
        low = min(s_noise * np.sqrt(2 * np.log(1e2)), high)
    strong = nms & (mag >= high)
    weak = nms & (mag >= low)
    lab, n = ndimage.label(weak, structure=np.ones((3, 3)))
    keep = np.zeros(n + 1, bool)
    keep[np.unique(lab[strong])] = True
    keep[0] = False
    edges = keep[lab]
    if not return_all:
        return edges
    out = {"edges": edges, "mag": mag, "phi": phi, "gx": gx, "gy": gy}
    if subpixel:
        ys, xs = np.nonzero(edges)
        m0, mp, mm = mag[ys, xs], m_plus[ys, xs], m_minus[ys, xs]
        den = mm - 2 * m0 + mp
        delta = np.where(np.abs(den) > 1e-9, 0.5 * (mm - mp) / den, 0.0)
        delta = np.clip(delta, -0.5, 0.5)
        out["points"] = np.column_stack([xs + delta * c[ys, xs], ys + delta * s[ys, xs]])
        out["normals"] = np.column_stack([c[ys, xs], s[ys, xs]])
    return out
