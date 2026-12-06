r"""Sub-pixel refinement of approximately placed quadrilateral corners.

Hand-placed corners on a 960x540 frame are good to ~1 px at best.  Each side of
the quadrilateral is a straight image edge (or a painted stripe), so we refine
each side independently and intersect adjacent sides:

1. sample n points along the side (skipping 15 % near each corner, where the
   adjacent side and occluders such as the rim interfere);
2. at each, read a 1-D profile of a scalar image along the side's normal,
   +-band px, by bilinear interpolation;
3. ``mode="edge"``: the 50 % level crossing next to the largest signed derivative (the
   expected polarity is "inside brighter than outside" for the white field
   inside a dark frame); ``mode="ridge"``: the location of the profile
   maximum (centre-line of a painted stripe, e.g. the red shooter's square);
   sub-pixel by a 3-point parabola;
4. total-least-squares line fit with iterative 2-sigma outlier rejection;
5. corners = intersections of consecutive lines (homogeneous cross products).

Returns the refined corners and per-side line-fit residual RMS (px).
"""
from __future__ import annotations

import cv2
import numpy as np


def bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return cv2.remap(img.astype(np.float32), x.astype(np.float32), y.astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def redness(bgr: np.ndarray) -> np.ndarray:
    b, g, r = [bgr[..., i].astype(np.float32) for i in range(3)]
    return r - 0.5 * (g + b)


def gray(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)


def _tls_line(P: np.ndarray, iters: int = 3):
    keep = np.ones(len(P), bool)
    for _ in range(iters):
        c = P[keep].mean(0)
        _, _, Vt = np.linalg.svd(P[keep] - c)
        n = Vt[1]
        d = (P - c) @ n
        s = max(np.std(d[keep]), 0.15)
        new = np.abs(d) < 2.0 * s + 0.1
        if new.sum() < 4 or np.array_equal(new, keep):
            break
        keep = new
    c = P[keep].mean(0)
    _, _, Vt = np.linalg.svd(P[keep] - c)
    n = Vt[1]
    rms = float(np.sqrt(np.mean(((P[keep] - c) @ n) ** 2)))
    return np.array([n[0], n[1], -n @ c]), rms, int(keep.sum())


def refine_quad(scalar: np.ndarray, quad, mode: str = "edge", band: float = 3.0, n: int = 24,
                trim: float = 0.15, step: float = 0.25, sides=(0, 1, 2, 3)):
    """quad: 4x2 corners in order TL, TR, BR, BL.  scalar: float image.

    mode="edge": inside brighter than outside (largest drop going outward).
    mode="ridge": the profile maximum (stripe centre-line).
    Sides not in `sides` keep the line through the given corners.
    """
    Q = np.asarray(quad, float)
    ctr = Q.mean(0)
    lines, rms, used = [], [], []
    sm = cv2.GaussianBlur(scalar.astype(np.float32), (0, 0), 0.7)
    offs = np.arange(-band, band + 1e-9, step)
    for s in range(4):
        a, b = Q[s], Q[(s + 1) % 4]
        if s not in sides:
            l = np.cross(np.r_[a, 1], np.r_[b, 1])
            lines.append(l / np.hypot(l[0], l[1])); rms.append(np.nan); used.append(0)
            continue
        d = (b - a) / np.linalg.norm(b - a)
        nrm = np.array([-d[1], d[0]])
        if nrm @ (ctr - a) > 0:       # make the normal point OUTWARD
            nrm = -nrm
        pts = []
        for lam in np.linspace(trim, 1 - trim, n):
            p = a + lam * (b - a)
            xs, ys = p[0] + offs * nrm[0], p[1] + offs * nrm[1]
            prof = bilinear(sm, xs[None], ys[None]).ravel()
            if mode == "edge":
                g = -np.gradient(prof)          # outward drop
            else:
                g = prof
            k = int(np.argmax(g))
            if k == 0 or k == len(g) - 1:
                continue
            if mode == "edge":
                # sub-pixel: the profile's 50 % crossing between the inside and outside levels
                # (bilinear sampling makes the derivative piecewise constant, so a parabola on
                # the gradient peak is biased by up to half a pixel)
                hi_, lo_ = prof[: k + 1].max(), prof[k:].min()
                mid = 0.5 * (hi_ + lo_)
                j = k
                while j > 0 and prof[j] < mid:
                    j -= 1
                while j < len(prof) - 1 and prof[j + 1] >= mid:
                    j += 1
                if j >= len(prof) - 1 or prof[j] == prof[j + 1]:
                    continue
                o = offs[j] + step * (prof[j] - mid) / (prof[j] - prof[j + 1])
            else:
                den = g[k - 1] - 2 * g[k] + g[k + 1]
                dk = 0.5 * (g[k - 1] - g[k + 1]) / den if den < 0 else 0.0
                o = offs[k] + dk * step
            pts.append(p + o * nrm)
        if len(pts) < 5:
            l = np.cross(np.r_[a, 1], np.r_[b, 1])
            lines.append(l / np.hypot(l[0], l[1])); rms.append(np.nan); used.append(0)
            continue
        l, r, k = _tls_line(np.array(pts))
        lines.append(l); rms.append(r); used.append(k)
    out = []
    for s in range(4):
        p = np.cross(lines[(s - 1) % 4], lines[s])
        out.append(p[:2] / p[2])
    return np.array(out), np.array(rms), used
