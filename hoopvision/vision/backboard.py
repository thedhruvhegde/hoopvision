r"""Classical backboard keypoint localisation by model-based edge alignment.

Keypoints (constants.backboard_keypoints_plane): the 4 corners of the white
field inside the painted outer frame, and the 4 centre-line corners of the
shooter's square.  Both are exactly known on the board plane, so the whole
problem is to estimate ONE plane-to-image homography H; the keypoints are then
simply  x_k = H X_k  and are mutually consistent by construction.

Pipeline (v2)
-------------
1. **Board-region proposals.**  Bright & unsaturated pixels in HSV, with the
   brightness threshold taken both fixed (V > 170) and adaptively (Otsu's
   threshold on V among unsaturated pixels, clamped to [120, 215]); a 5x5
   opening removes thin net strings.  Up to three compact connected components
   per threshold (score = area * fill^2) are kept -- the largest bright blob is
   NOT always the board (white court lines, shirts, sky) -- together with any
   bright pieces inside the component's enlarged bounding box (the rim can cut
   the field in two).  Each proposal's convex hull gives initial quads
   (Douglas-Peucker, diagonal extremes, minimum-area rectangle) in all four
   cyclic corner orders whose "up" direction points up in the image.

2. **Edge alignment (RAPiD / moving-edges style).**  The board carries 8
   straight, high-contrast model lines -- exactly the lines whose
   intersections are the keypoints (EDGES):
     * the 4 edges of the white field: one step edge whose *polarity* is known
       (brighter on the field side);
     * the 4 centre-lines of the dark shooter's-square stripe: measured as the
       midpoint of an opposite-polarity edge PAIR (bright->dark entering the
       stripe, dark->bright leaving it) with unknown width.
   For a hypothesis H each line is sampled at fixed plane positions (every
   2 cm), projected, and a 1-D search along the image normal n examines
   g(s) = grad I(p + s n) . n.  For a field edge the nearest local maximum of g
   above a noise-adaptive threshold is taken; requiring g > 0 (correct
   polarity) rejects the outer black-frame/wall edge, the rim and the stripe's
   own edges.  A parabola through the three samples around the peak gives the
   sub-pixel offset.  For a stripe the pair whose midpoint is nearest to the
   prediction is taken: the derivative-of-Gaussian response to a dark bar is
   antisymmetric about its centre for ANY width, so the midpoint is unbiased
   even when the painted / imaged width differs from the 2-inch model
   (paint variation, blooming, defocus) and even when the bar is thinner than
   the blur.  (Fitting the two stripe edges at their model offsets was biased
   by 1-2 px on oblique views -- measured, see results/calib_diag.)

3. **Line-DLT with IRLS.**  Each measured edge point x_i must lie on the image
   of its model line L_i (homogeneous line in plane coordinates).  With
   G = H^{-1} (image -> plane), the image line is l_i = G^T L_i and
        L_i^T G x_i = 0    <=>    (L_i (x) x_i)^T vec(G) = 0 ,
   ONE linear equation in the 9 entries of G per edge point (Kronecker product,
   row-major vec).  Stacking gives A g = 0, solved by SVD after Hartley
   normalisation of both image points and plane lines (lines transform
   contravariantly: L_n = S^{-T} L).  The algebraic residual is turned into the
   geometric point-to-line distance
        d_i = L_i^T G x_i / || (G^T L_i)_{1:2} ||
   by iteratively re-weighting rows with 1 / ||(G^T L_i)_{1:2}||^2 (the
   classical IRLS trick that turns an algebraic into a geometric error),
   multiplied by Tukey biweights on d_i so occluded or
   mismatched samples (rim, net, bracket, shooter) drop out.  Lines of only two
   plane directions are enough: 2 horizontal + 2 vertical lines, no three
   concurrent, determine a homography; parallel extras add cross-ratio
   constraints.  The search band shrinks coarse-to-fine (~10 % of the board
   size down to 2 px) and the samples are re-measured at every stage.

4. **Verify and choose.**  Every hypothesis is scored by its *edge support*:
        S(H) = (1/M) sum_samples exp(-d_s^2 / (2 * 0.7^2)) ,
   where d_s is the offset of the nearest correct-polarity edge (or stripe
   pair) within 2.5 px of each model sample (0 if none) and stripe samples
   count twice (an edge pair).  Because M is fixed by the
   model (not by what was found), S rewards a hypothesis that explains MORE of
   the board, unlike the old DLT-consistency score, which a wrong but
   self-consistent quad could also minimise.  The best-supported hypothesis
   wins; a geometric guard rejects upside-down / mirrored solutions.

The old line-intersection refiner (Canny + RANSAC/TLS per line) is kept as
`_refine_from_quad` for reference / ablation.
"""
from __future__ import annotations

import cv2
import numpy as np

from .. import constants as C
from ..geometry.homography import apply_h, dlt_homography
from ..geometry.ransac import ransac
from .canny import _bilinear, canny
from .filters import gaussian_blur, sobel
from .hough import fit_line_tls, intersect

# model lines as (corner i, corner j); first 4 = white field, last 4 = shooter's square
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4)]

SAMPLE_SPACING_M = 0.02      # model sampling density on the board plane
SUPPORT_SIGMA_PX = 0.7       # width of the support kernel in the verification score


def median_background(frames: list[np.ndarray], step: int = 3, rows: int = 90) -> np.ndarray:
    """Temporal median: removes objects that cover a pixel in < 50 % of frames.
    Computed in horizontal strips to bound memory (uint8 stack per strip)."""
    sub = frames[::step]
    H = sub[0].shape[0]
    out = np.empty_like(sub[0])
    for y0 in range(0, H, rows):
        out[y0:y0 + rows] = np.median(np.stack([f[y0:y0 + rows] for f in sub]), axis=0).astype(np.uint8)
    return out


# ============================================================ region proposals
def _otsu(values: np.ndarray) -> float:
    """Otsu's threshold: maximise the between-class variance
    sigma_b^2(t) = w_0(t) w_1(t) (mu_0(t) - mu_1(t))^2 over a 256-bin histogram."""
    h = np.bincount(values.astype(np.uint8).ravel(), minlength=256).astype(float)
    p = h / max(h.sum(), 1)
    w0 = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mt = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = (mt * w0 - mu) ** 2 / (w0 * (1 - w0))
    sb[~np.isfinite(sb)] = 0
    return float(np.argmax(sb))


def _components(mask: np.ndarray, k: int = 3):
    """Top-k compact components (score = area * fill^2, fill = area / bbox area),
    each merged with bright pieces inside its enlarged bounding box."""
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return []
    sc = np.array([stats[i, 4] * (stats[i, 4] / max(stats[i, 2] * stats[i, 3], 1)) ** 2 if stats[i, 4] > 120 else -1
                   for i in range(n)])
    sc[0] = -1
    out = []
    for best in np.argsort(-sc)[:k]:
        if sc[best] <= 0:
            break
        x, y, w, h, _ = stats[best]
        keep = [best]
        for i in range(1, n):
            cx, cy = cent[i]
            if i != best and stats[i, 4] > 30 and x - 0.15 * w < cx < x + 1.15 * w and y - 0.1 * h < cy < y + 1.4 * h:
                keep.append(i)
        out.append(np.isin(lab, keep))
    return out


def _hull(region: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(region)
    return cv2.convexHull(np.column_stack([xs, ys]).astype(np.float32)).reshape(-1, 2)


def board_region(bgr: np.ndarray, s_max=60, v_min=170):
    """White board field: bright & unsaturated pixels; a 5x5 opening removes
    thin net strings; the largest compact component plus any bright pieces
    inside its (enlarged) bounding box -- the rim can cut the field in two --
    form the region whose convex hull initialises the quad."""
    regs = board_regions(bgr, s_max, (v_min,), k=1)
    if not regs:
        raise RuntimeError("no bright region")
    return regs[0]


def board_regions(bgr: np.ndarray, s_max=60, v_mins=(170, None), k: int = 3):
    """Region proposals [(hull, mask), ...] for several brightness thresholds
    (None = adaptive Otsu threshold among unsaturated pixels, see module doc)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    unsat = hsv[..., 1] < s_max
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    out, seen = [], []
    for v_min in v_mins:
        if v_min is None:
            v = hsv[..., 2][unsat]
            if v.size < 100:
                continue
            v_min = float(np.clip(_otsu(v), 120, 215))
        m = (unsat & (hsv[..., 2] > v_min)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ker)
        for reg in _components(m, k):
            # skip near-duplicates of an earlier proposal (IoU > 0.9)
            if any((reg & s).sum() > 0.9 * (reg | s).sum() for s in seen):
                continue
            seen.append(reg)
            out.append((_hull(reg), reg))
    return out


# ============================================================ initial quads
def _valid_quad(c: np.ndarray, min_side: float = 6.0) -> bool:
    """Non-degeneracy: finite, convex (consistent cross-product signs), sides not tiny."""
    if not np.all(np.isfinite(c)):
        return False
    q = c[:4]
    sides = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]

    def cross2(a, b):
        return a[0] * b[1] - a[1] * b[0]
    cr = [cross2(q[(i + 1) % 4] - q[i], q[(i + 2) % 4] - q[(i + 1) % 4]) for i in range(4)]
    return min(sides) > min_side and (all(v > 0 for v in cr) or all(v < 0 for v in cr))


def quad_from_hull(hull: np.ndarray) -> np.ndarray:
    """TL, TR, BR, BL (visual) from the hull via Douglas-Peucker bisection."""
    h = hull.astype(np.float32).reshape(-1, 1, 2)
    peri = cv2.arcLength(h, True)
    lo, hi, quad = 0.0, 0.2 * peri, None
    for _ in range(40):
        eps = 0.5 * (lo + hi)
        ap = cv2.approxPolyDP(h, eps, True).reshape(-1, 2)
        if len(ap) > 4:
            lo = eps
        elif len(ap) < 4:
            hi = eps
        else:
            quad = ap.astype(float)
            break
    if quad is None:
        sm, d = hull.sum(1), hull[:, 0] - hull[:, 1]
        quad = np.array([hull[np.argmin(sm)], hull[np.argmax(d)], hull[np.argmax(sm)], hull[np.argmin(d)]], float)
    return _order_quad(quad)


def _order_quad(quad: np.ndarray) -> np.ndarray:
    """Clockwise in the image (y down), starting with the top edge."""
    x, y = quad[:, 0], quad[:, 1]
    if 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) < 0:
        quad = quad[::-1]
    k = int(np.argmin([quad[i, 1] + quad[(i + 1) % 4, 1] for i in range(4)]))
    return np.roll(quad, -k, axis=0)


def candidate_quads(hull: np.ndarray) -> list[np.ndarray]:
    """Several initial quads: Douglas-Peucker, diagonal extremes, min-area rectangle."""
    out = [quad_from_hull(hull)]
    sm, d = hull.sum(1), hull[:, 0] - hull[:, 1]
    out.append(_order_quad(np.array([hull[np.argmin(sm)], hull[np.argmax(d)], hull[np.argmax(sm)],
                                     hull[np.argmin(d)]], float)))
    box = cv2.boxPoints(cv2.minAreaRect(hull.astype(np.float32)))
    out.append(quad_from_hull(box))
    return out


def _quad_hypotheses(q: np.ndarray, max_tilt_deg: float = 70.0) -> list[np.ndarray]:
    """All 4 cyclic corner orders of a clockwise quad whose 'up' direction
    (bottom-edge midpoint -> top-edge midpoint) is within max_tilt of image up.
    The board is seen from the front, so the cyclic order is never mirrored."""
    out = []
    for k in range(4):
        r = np.roll(q, -k, axis=0)
        up = 0.5 * (r[0] + r[1]) - 0.5 * (r[2] + r[3])
        if np.linalg.norm(up) > 0 and -up[1] / np.linalg.norm(up) > np.cos(np.radians(max_tilt_deg)):
            out.append(r)
    return out


def _h_from_quad(q: np.ndarray) -> np.ndarray:
    """Homography from the white-field corners to an image quad ordered TL, TR, BR, BL.
    Seen from the court, world +x is image-LEFT (the camera's right axis is -x)."""
    wc = C.backboard_white_corners_plane()          # (-x,top), (+x,top), (+x,bot), (-x,bot)
    return dlt_homography(wc[[1, 0, 3, 2]], q)


# ============================================================ model edges
def _plane_line(a, b):
    """Homogeneous plane line through a and b: L = a~ x b~."""
    return np.cross(np.r_[a, 1.0], np.r_[b, 1.0])


class _Model:
    r"""The 8 model lines (same order as EDGES) and fixed plane samples on them.

    * lines 0-3: edges of the white field -- a single step edge, brighter on the
      field side (unit plane normal `nb` points into the field);
    * lines 4-7: centre-lines of the dark shooter's-square stripe, measured as
      the MIDPOINT of an opposite-polarity edge pair (`nb` points into the square).

    Why the stripe is measured by its centre and not by its two edges: the
    derivative-of-Gaussian response to a dark bar of ANY width w is
    antisymmetric about the bar's centre-line, so the midpoint of its negative
    and positive extrema is an unbiased centre estimate even when the imaged
    width differs from the 2-inch model width (paint variation, blooming of the
    bright field, defocus, or a renderer that does not foreshorten line widths)
    and even when the bar is narrower than the blur so its edges merge.
    Samples are spaced every SAMPLE_SPACING_M on the plane over 8-92 % of each
    segment (corners are rounded / ambiguous), so the sample count M is fixed by
    the model and not by the hypothesis.
    """

    def __init__(self):
        K = C.backboard_keypoints_plane()
        P, seg, NB = [], [], []
        ctr_field = np.array([0.0, C.BACKBOARD_BOTTOM + C.BACKBOARD_HEIGHT / 2])
        ctr_sq = np.array([0.0, C.INNER_BOX_BOTTOM + C.INNER_BOX_HEIGHT / 2])
        self.L = np.zeros((8, 3))
        for e, (i, j) in enumerate(EDGES):
            a, b = K[i], K[j]
            n_s = max(6, int(round(np.linalg.norm(b - a) / SAMPLE_SPACING_M)))
            t = np.linspace(0.08, 0.92, n_s)
            P.append(a + t[:, None] * (b - a))
            seg.append(np.full(n_s, e))
            u = (b - a) / np.linalg.norm(b - a)
            nrm = np.array([-u[1], u[0]])
            ctr = ctr_field if e < 4 else ctr_sq
            NB.append(nrm if (ctr - a) @ nrm > 0 else -nrm)
            self.L[e] = _plane_line(a, b)
        self.P = np.vstack(P)
        self.seg = np.concatenate(seg)
        self.nb = np.array(NB)
        self.A = K[[i for i, _ in EDGES]]
        self.B = K[[j for _, j in EDGES]]
        self.weight = np.where(self.seg < 4, 1.0, 2.0)   # a stripe sample = an edge pair
        self.M_total = float(self.weight.sum())


_MODEL = None


def _get_model() -> _Model:
    global _MODEL
    if _MODEL is None:
        _MODEL = _Model()
    return _MODEL


class _EdgeImage:
    r"""Precomputed gradient images.

    I_s = G_sigma * I;  (I_x, I_y) by Sobel on I_s.  The directional derivative
    along a unit normal n is  g = n . grad I.  Noise threshold from the Rayleigh
    model used in canny.py: for i.i.d. noise each gradient component is
    ~N(0, s^2), so s = median|grad I| / sqrt(2 ln 2) (most pixels are flat);
    a directional peak is accepted above 4 s  (P(false alarm) ~ 3e-5 per sample).
    """

    def __init__(self, bgr: np.ndarray, sigma: float = 1.0):
        I = bgr.astype(float)
        if I.ndim == 3:
            I = I @ np.array([0.114, 0.587, 0.299])
        S = gaussian_blur(I, sigma)
        self.gx, self.gy = sobel(S)
        mag = np.hypot(self.gx, self.gy)
        self.s_noise = max(float(np.median(mag)) / np.sqrt(2 * np.log(2)), 1e-3)
        self.shape = I.shape

    def edge_profile(self, Q, n):
        """g(s) = grad I(Q) . n and the fraction of gradient energy along n."""
        gx = _bilinear(self.gx, Q[..., 0], Q[..., 1])
        gy = _bilinear(self.gy, Q[..., 0], Q[..., 1])
        g = gx * n[:, None, 0] + gy * n[:, None, 1]
        return g, g ** 2 / np.maximum(gx ** 2 + gy ** 2, 1e-12)


def _peaks(g: np.ndarray, ok: np.ndarray, offs: np.ndarray) -> np.ndarray:
    r"""Sub-pixel positions of the local maxima of g along each row (NaN elsewhere).
    Parabola through (g_-, g_0, g_+) at spacing h:  delta = h (g_- - g_+) / (2 (g_- - 2 g_0 + g_+))."""
    out = np.full(g.shape, np.nan)
    gm, g0, gp = g[:, :-2], g[:, 1:-1], g[:, 2:]
    loc = (g0 >= gm) & (g0 > gp) & ok[:, 1:-1]
    den = gm - 2 * g0 + gp
    with np.errstate(divide="ignore", invalid="ignore"):
        delta = np.where(np.abs(den) > 1e-12, 0.5 * (gm - gp) / den, 0.0)
    h = offs[1] - offs[0]
    out[:, 1:-1] = np.where(loc, offs[None, 1:-1] + np.clip(delta, -0.5, 0.5) * h, np.nan)
    return out


def _nearest(pos: np.ndarray):
    """Per row the finite entry closest to 0 -> (offset, found)."""
    d = np.where(np.isfinite(pos), np.abs(pos), np.inf)
    j = np.argmin(d, axis=1)
    o = pos[np.arange(len(pos)), j]
    return o, np.isfinite(o)


def _measure(H: np.ndarray, E: _EdgeImage, band: float, step: float = 0.5):
    r"""Measure all model samples under hypothesis H.

    For every sample X (plane) the image point p = H X and the unit image
    normal n of the projected model line (oriented toward the field / square
    interior) define the 1-D profile  g(s) = grad I(p + s n) . n,  |s| <= band.
      * field edge: nearest local max of g with g > 4 s_noise and the gradient
        within 45 deg of n  ->  x = p + s* n;
      * stripe: nearest pair (s_-, s_+) with a NEGATIVE peak (bright -> dark
        entering the stripe) at s_- < s_+ and a POSITIVE peak (dark -> bright
        leaving it) at s_+, separation <= w_max; the centre is (s_- + s_+)/2.
        w_max = clip(max(2.5 w_side, 1.5 max_sides w), 4, 25) px with w the
        predicted imaged stripe width.
    Returns (x, Lp, w0, seg) -- measured points, the PLANE line each must lie
    on, its base weight (2 for stripe pairs), and the model line index.
    """
    mod = _get_model()
    P = mod.P
    p = apply_h(H, P)
    p2 = apply_h(H, P + 1e-3 * mod.nb[mod.seg])          # a point on the interior side
    a = apply_h(H, mod.A)
    b = apply_h(H, mod.B)
    u = b - a
    n_seg = np.column_stack([-u[:, 1], u[:, 0]]) / np.maximum(np.linalg.norm(u, axis=1), 1e-9)[:, None]
    n = n_seg[mod.seg]
    sgn = np.sign(np.sum((p2 - p) * n, axis=1))
    sgn[sgn == 0] = 1
    n = n * sgn[:, None]
    h_img, w_img = E.shape
    inside = (p[:, 0] > 2) & (p[:, 0] < w_img - 3) & (p[:, 1] > 2) & (p[:, 1] < h_img - 3)
    thr = 4.0 * E.s_noise
    xs, Ls, ws, segs = [], [], [], []

    idx = np.flatnonzero(inside & (mod.seg < 4))
    if len(idx):
        offs = np.arange(-band, band + 1e-9, step)
        Q = p[idx, None, :] + offs[None, :, None] * n[idx, None, :]
        g, frac = E.edge_profile(Q, n[idx])
        o, f = _nearest(_peaks(g, (g > thr) & (frac > 0.5), offs))
        k = idx[f]
        xs.append(p[k] + o[f, None] * n[k]); segs.append(mod.seg[k])

    idx = np.flatnonzero(inside & (mod.seg >= 4))
    if len(idx):
        # predicted imaged stripe width per side (plane offset +-BORDER_WIDTH/2 along nb)
        hw = 0.5 * C.BORDER_WIDTH
        mids = 0.5 * (mod.A[4:] + mod.B[4:])
        wpred = np.linalg.norm(apply_h(H, mids + hw * mod.nb[4:]) - apply_h(H, mids - hw * mod.nb[4:]), axis=1)
        wmax_side = np.clip(np.maximum(2.5 * wpred, 1.5 * wpred.max()), 4.0, 25.0)
        ext = 0.5 * wmax_side.max() + 1.0
        offs = np.arange(-band - ext, band + ext + 1e-9, step)
        Q = p[idx, None, :] + offs[None, :, None] * n[idx, None, :]
        g, frac = E.edge_profile(Q, n[idx])
        pos_p = _peaks(g, (g > thr) & (frac > 0.5), offs)        # dark -> bright (leaving the stripe)
        pos_m = _peaks(-g, (-g > thr) & (frac > 0.5), offs)      # bright -> dark (entering it)
        sep = pos_p[:, None, :] - pos_m[:, :, None]               # (M, K-, K+)
        wmax = wmax_side[mod.seg[idx] - 4][:, None, None]
        mid = 0.5 * (pos_p[:, None, :] + pos_m[:, :, None])
        valid = (sep > 0.3) & (sep <= wmax) & (np.abs(mid) <= band)
        cost = np.where(valid, np.abs(mid), np.inf).reshape(len(idx), -1)
        j = np.argmin(cost, axis=1)
        f = np.isfinite(cost[np.arange(len(idx)), j])
        o = mid.reshape(len(idx), -1)[np.arange(len(idx)), j]
        k = idx[f]
        xs.append(p[k] + o[f, None] * n[k]); segs.append(mod.seg[k])
    if not xs:
        return np.zeros((0, 2)), np.zeros((0, 3)), np.zeros(0), np.zeros(0, int)
    seg = np.concatenate(segs)
    return np.vstack(xs), mod.L[seg], mod.weight[seg], seg


def _support(H: np.ndarray, E: _EdgeImage, band: float = 2.5) -> float:
    r"""Edge-alignment score  S(H) = (1/M) sum_i w_i exp(-d_i^2 / 2 sigma^2) in [0, 1]:
    the expected fraction of model samples that have a correct-polarity edge at
    their predicted position (d_i = measured offset, M fixed by the model)."""
    x, Lp, w, _ = _measure(H, E, band)
    if not len(x):
        return 0.0
    G = np.linalg.inv(H)
    d = _line_dist(G, Lp, x)
    return float(np.sum(w * np.exp(-0.5 * (d / SUPPORT_SIGMA_PX) ** 2)) / _get_model().M_total)


def _line_dist(G: np.ndarray, Lp: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Signed image distance of x_i to the image line l_i = G^T L_i."""
    l = Lp @ G                                   # rows: (G^T L_i)^T = L_i^T G
    return (np.sum(l[:, :2] * x, axis=1) + l[:, 2]) / np.maximum(np.linalg.norm(l[:, :2], axis=1), 1e-12)


def _norm_T(x: np.ndarray) -> np.ndarray:
    """Hartley normalisation: zero mean, mean distance sqrt(2)."""
    mu = x.mean(0)
    s = np.sqrt(2) / max(np.linalg.norm(x - mu, axis=1).mean(), 1e-12)
    return np.array([[s, 0, -s * mu[0]], [0, s, -s * mu[1]], [0, 0, 1.0]])


def homography_from_point_line(x: np.ndarray, Lp: np.ndarray, w: np.ndarray | None = None,
                               G0: np.ndarray | None = None, iters: int = 4, tukey_c: float | None = 4.685):
    r"""Image->plane homography G = H^{-1} from image points x_i lying on plane lines L_i.

    Each correspondence gives one linear equation  (L_i (x) x_i)^T vec(G) = 0 .
    In normalised coordinates  x_n = T x  (image) and  L_n = S^{-T} L  (plane lines,
    contravariant) we solve for G_n = S G T^{-1}, since L_n^T G_n x_n = L^T G x.
    IRLS: rows are weighted by  w_i * rho_i / ||(G^T L_i)_{1:2}||^2  using the
    previous G, which turns the algebraic error into the geometric point-to-line
    distance; rho_i are Tukey biweights of the distances with a MAD scale.
    Returns (H, distances, robust weights).  Raises LinAlgError if degenerate.
    """
    n = len(x)
    if n < 12:
        raise np.linalg.LinAlgError("too few edge measurements")
    w = np.ones(n) if w is None else w
    T = _norm_T(x)
    corners = C.backboard_keypoints_plane()
    S = _norm_T(corners)
    xn = np.column_stack([x, np.ones(n)]) @ T.T
    Ln = Lp @ np.linalg.inv(S)                         # rows L^T S^{-1} = (S^{-T} L)^T
    Ln /= np.linalg.norm(Ln, axis=1, keepdims=True)
    A = (Ln[:, :, None] * xn[:, None, :]).reshape(n, 9)
    rho = np.ones(n)
    G = G0
    d = np.zeros(n)
    SinvT_L = np.linalg.norm(Lp @ np.linalg.inv(S), axis=1)   # ||S^{-T} L_i||
    for _ in range(iters):
        if G is not None:
            # algebraic residual of the normalised row  e_i = d_i ||(G^T L_i)_{1:2}|| / ||S^{-T} L_i||
            # (up to one global scale), so weighting by 1/geo_i^2 makes  sum wr e^2 = sum d^2
            geo = np.linalg.norm((Lp @ G)[:, :2], axis=1) / SinvT_L
            d = _line_dist(G, Lp, x)
            if tukey_c is not None:
                sc = max(1.4826 * np.median(np.abs(d)), 0.4)
                u = d / (tukey_c * sc)
                rho = np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0.0)
            wr = w * rho / np.maximum(geo, 1e-12) ** 2
        else:
            wr = w * rho
        if np.count_nonzero(wr) < 12:
            raise np.linalg.LinAlgError("too few inliers")
        _, sv, Vt = np.linalg.svd(A * np.sqrt(wr)[:, None], full_matrices=False)
        if sv[-2] < 1e-9 * sv[0]:
            raise np.linalg.LinAlgError("degenerate edge configuration")
        Gn = Vt[-1].reshape(3, 3)
        G = np.linalg.inv(S) @ Gn @ T
        G /= np.linalg.norm(G)
    d = _line_dist(G, Lp, x)
    return np.linalg.inv(G), d, rho


def _refine_edges(H: np.ndarray, E: _EdgeImage, size: float, n_final: int = 3):
    """Coarse-to-fine edge alignment from an initial homography (see module doc)."""
    band = float(np.clip(0.10 * size, 4.0, 30.0))
    schedule = []
    while band > 2.0:
        schedule += [band, band]
        band *= 0.5
    schedule += [2.0] * n_final
    for bd in schedule:
        x, Lp, w, seg = _measure(H, E, bd)
        # identifiability: >= 2 'horizontal' (0, 2, 4, 6) and >= 2 'vertical' model lines observed
        obs = np.bincount(seg, minlength=8) >= 3
        if obs[[0, 2, 4, 6]].sum() < 2 or obs[[1, 3, 5, 7]].sum() < 2:
            raise np.linalg.LinAlgError("edge support does not determine H")
        if len(x) < 12:
            raise np.linalg.LinAlgError("no edge support")
        Hn, _, _ = homography_from_point_line(x, Lp, w, G0=np.linalg.inv(H), iters=3)
        H = Hn / Hn[2, 2] if abs(Hn[2, 2]) > 1e-12 else Hn
    return H


def _upright(H: np.ndarray) -> bool:
    """Guard against mirrored / upside-down solutions.

    (i) The board's +z axis must point up in the image (within 75 deg; phones
    are roughly level).  (ii) The board must be seen from its FRONT (court
    side): from the front, world +x appears image-LEFT, so the white-field
    corners (+x,top), (-x,top), (-x,bot), (+x,bot) must appear in clockwise
    image order (TL, TR, BR, BL), i.e. with positive shoelace area in image
    coordinates (y down).  A mirrored H -- the back of the board -- has the
    opposite orientation and is rejected."""
    wc = C.backboard_white_corners_plane()
    q = apply_h(H, wc)
    if not np.all(np.isfinite(q)):
        return False
    up = 0.5 * (q[0] + q[1]) - 0.5 * (q[2] + q[3])
    if np.linalg.norm(up) == 0 or -up[1] / np.linalg.norm(up) < np.cos(np.radians(75)):
        return False
    # image order of (+x,top), (-x,top), (-x,bot), (+x,bot) must be clockwise (TL, TR, BR, BL)
    r = q[[1, 0, 3, 2]]
    x, y = r[:, 0], r[:, 1]
    area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    return area > 0 and _valid_quad(r)


def detect_backboard(bgr: np.ndarray, iters: int = 3, return_debug: bool = False):
    """8 backboard keypoints (order of constants.backboard_keypoints_plane).

    Region proposals -> initial quads -> coarse-to-fine edge alignment of the
    full board model -> the hypothesis with the highest edge support wins.
    `iters` is kept for API compatibility (number of final 2-px alignment rounds).
    """
    model = C.backboard_keypoints_plane()
    regs = board_regions(bgr)
    if not regs:
        raise RuntimeError("no bright region")
    E = _EdgeImage(bgr)
    best, best_score, tried = None, -1.0, []
    seen_H = []
    for hull, _ in regs:
        if len(hull) < 4:
            continue
        for q0 in candidate_quads(hull):
            if not _valid_quad(q0, 4.0):
                continue
            for q in _quad_hypotheses(q0):
                H0 = _h_from_quad(q)
                # skip hypotheses whose start is within 1.5 px of one already refined
                kp0 = apply_h(H0, model)
                if any(np.max(np.linalg.norm(kp0 - s, axis=1)) < 1.5 for s in seen_H):
                    continue
                seen_H.append(kp0)
                size = np.mean([np.linalg.norm(q[i] - q[(i + 1) % 4]) for i in range(4)])
                try:
                    H = _refine_edges(H0, E, size, n_final=max(iters, 1))
                except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                    continue
                if not _upright(H):
                    continue
                corners = apply_h(H, model)
                if not (_valid_quad(corners[:4]) and _valid_quad(corners[4:], 3.0)):
                    continue
                sc = _support(H, E)
                tried.append((sc, q))
                if sc > best_score:
                    best, best_score = (corners, H, q), sc
    if best is None:
        raise RuntimeError("backboard not found")
    corners, H, q = best
    if return_debug:
        G = np.linalg.inv(H)
        mod = _get_model()
        lines = []
        for (i, j) in EDGES:
            l = G.T @ _plane_line(model[i], model[j])
            lines.append(l / np.linalg.norm(l[:2]))
        dbg = {"H": H, "lines": lines, "init_quad": q, "score": best_score, "support": best_score,
               "hypotheses": tried, "n_samples": mod.M_total,
               "edges": canny(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), sigma=1.0)}
        return corners, dbg
    return corners


# ============================================================ legacy refiner
def ransac_line(P: np.ndarray, thr: float = 1.0, rng=None) -> np.ndarray | None:
    if len(P) < 8:
        return None

    def fit(idx):
        a, b = P[idx]
        if np.linalg.norm(b - a) < 1e-6:
            return None
        l = np.cross(np.r_[a, 1], np.r_[b, 1])
        return l / np.linalg.norm(l[:2])

    res = ransac(len(P), 2, fit, lambda l: np.abs(P @ l[:2] + l[2]), thr, max_iters=300,
                 refit=lambda idx: fit_line_tls(P[idx]), rng=rng or np.random.default_rng(0))
    return res.model if res.inliers.sum() >= 8 else None


def _refine_from_quad(q, ed, iters):
    """v1 refiner (kept for ablation): per-line Canny/RANSAC/TLS fits and
    homogeneous line intersections, H re-estimated by DLT each round."""
    model = C.backboard_keypoints_plane()
    H = _h_from_quad(q)
    size = np.mean([np.linalg.norm(q[i] - q[(i + 1) % 4]) for i in range(4)])
    E, N = ed["points"], ed["normals"]

    lines = [None] * 8
    corners = apply_h(H, model)
    for it in range(iters):
        band = max(0.08 * size / 2 ** it, 1.5)
        corners = apply_h(H, model)
        center = apply_h(H, np.array([[0.0, C.BACKBOARD_BOTTOM + C.BACKBOARD_HEIGHT / 2]]))[0]
        for e, (i, j) in enumerate(EDGES):
            a, b = corners[i], corners[j]
            L = np.cross(np.r_[a, 1], np.r_[b, 1])
            L /= np.linalg.norm(L[:2])
            n = L[:2] if (center - a) @ L[:2] > 0 else -L[:2]   # normal toward the board interior
            d = np.abs(E @ L[:2] + L[2])
            tdir = (b - a) / np.linalg.norm(b - a)
            s = (E - a) @ tdir
            seglen = np.linalg.norm(b - a)
            sel = (d < band) & (s > 0.1 * seglen) & (s < 0.9 * seglen)
            sel &= (N @ n > 0.85) if e < 4 else (np.abs(N @ n) > 0.85)
            l = ransac_line(E[sel], thr=1.0) if e < 4 else (fit_line_tls(E[sel]) if sel.sum() >= 8 else None)
            lines[e] = l if l is not None else L
        new = np.array([corner_from_lines(lines, k) for k in range(8)])
        ok = np.all(np.isfinite(new), axis=1)
        if ok.sum() >= 4:
            H = dlt_homography(model[ok], new[ok])
            corners = new
    return corners, {"H": H, "lines": lines, "edges": ed["edges"], "init_quad": q}


def corner_from_lines(lines, k):
    inc = [e for e, (i, j) in enumerate(EDGES) if k in (i, j)]
    return intersect(lines[inc[0]], lines[inc[1]])


def rim_edge_points(bgr: np.ndarray, Cimg: np.ndarray, band: float = 4.0) -> np.ndarray:
    """Sub-pixel Canny edge points within `band` px (Sampson distance) of a predicted rim conic."""
    from ..geometry.conics import sampson_distance
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    pts = canny(gray, sigma=1.0, return_all=True, subpixel=True)["points"]
    return pts[np.abs(sampson_distance(Cimg, pts)) < band]
