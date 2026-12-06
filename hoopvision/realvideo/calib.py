r"""Calibration for third-party footage of NON-REGULATION backboards.

The core calibration (``geometry.calibration.calibrate_from_backboard``) needs the
metric board layout.  The outdoor boards in the third-party clips are not NBA
boards: measured in two independent views, the shooter's square spans 0.33 of the
white field's width and only 0.36 of its height (NBA: 0.35 and 0.47).  We therefore
treat the layout as unknown up to a few parameters and let the RIM -- the one
dimension that is the same on every playable hoop (inner diameter 18 in, 10 ft
high, ~15 cm in front of the board) -- fix the metric scale:

    unknowns  x = (w in so(3), t, f, W, Hh, z_top)
    W, Hh     width / height of the white field [m];  z_top its top edge height [m]
    keypoints : white-field corners at fractions (0|1, 0|1) and shooter's-square
                centre-line corners at measured fractions (fx, fy) of the white field
                X = W (1/2 - fx),  Y = board plane,  Z = z_top - fy Hh   (visual left = +x)
    residuals : keypoint reprojection / sigma_kp
                geometric distance of rim edge pixels to the projected rim circle / sigma_rim (soft-L1)
                (f - f_mu) / f_sigma               (focal prior; optional)
                (W - W_mu) / W_sigma etc.          (weak layout priors; optional)

Solved with scipy's trust-region least squares; the covariance is the
Gauss-Newton inverse at the optimum scaled by the reduced chi-square.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from .. import constants as C
from ..geometry.camera import Camera
from ..geometry.conics import distance_to_projected_circle, project_circle
from ..geometry.lie import exp_so3, log_so3

WHITE_FRACS = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)


def layout_world(W, Hh, ztop, fracs, plane_y=C.BACKBOARD_Y):
    fr = np.asarray(fracs, float)
    return np.column_stack([W * (0.5 - fr[:, 0]), np.full(len(fr), plane_y), ztop - fr[:, 1] * Hh])


@dataclass
class LayoutCalibration:
    camera: Camera
    layout: dict                      # W, Hh, ztop [m]
    kp_rmse: float
    rim_rmse: float
    n_rim: int
    cov: np.ndarray                   # 10x10 (w, t, f, W, Hh, ztop)
    focal_prior: tuple | None
    rim_pts: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    img_pts: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    world_pts: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))

    @property
    def sd(self) -> dict:
        s = np.sqrt(np.maximum(np.diag(self.cov), 0))
        return {"f": float(s[6]), "W": float(s[7]), "Hh": float(s[8]), "ztop": float(s[9]),
                "center_xyz": None}

    def to_dict(self) -> dict:
        c = self.camera
        return {"K": c.K.tolist(), "R": c.R.tolist(), "t": c.t.tolist(), "width": int(c.width),
                "height": int(c.height), "f": c.f, "center": c.center.tolist(), "layout": self.layout,
                "kp_rmse": self.kp_rmse, "rim_rmse": self.rim_rmse, "n_rim": self.n_rim,
                "sd": {k: v for k, v in self.sd.items() if v is not None},
                "focal_prior": None if self.focal_prior is None else list(self.focal_prior)}


def _cam(x, W, H):
    K = Camera.intrinsics(x[6], W / 2.0, H / 2.0)
    return Camera(K, exp_so3(x[:3]), x[3:6], W, H)


def fit_layout_calibration(img_pts, fracs, image_size, cam0: Camera, rim_pts=None, focal_prior=None,
                           layout0=(1.70, 1.00, 3.95), layout_prior=None, fix_layout=False,
                           sigma_kp=0.6, sigma_rim=1.0) -> LayoutCalibration:
    """img_pts (N,2) with fracs (N,2); cam0 initial camera; rim_pts (M,2) edge pixels on the rim.

    layout_prior: optional dict name -> (mu, sigma) for 'W', 'Hh', 'ztop'.
    fix_layout: keep (W, Hh, ztop) = layout0 (then this is a plain keypoint+rim calibration).
    """
    Wimg, Himg = image_size
    img_pts = np.asarray(img_pts, float)
    rim_pts = np.zeros((0, 2)) if rim_pts is None else np.asarray(rim_pts, float)
    x0 = np.concatenate([log_so3(cam0.R), cam0.t, [cam0.f], layout0])
    names = ["W", "Hh", "ztop"]

    def resid(x):
        lay = layout0 if fix_layout else x[7:10]
        cam = _cam(x, Wimg, Himg)
        X = layout_world(*lay, fracs)
        r = [((cam.project(X) - img_pts) / sigma_kp).ravel()]
        if len(rim_pts):
            r.append(distance_to_projected_circle(cam, C.RIM_CENTER, C.RIM_EDGE_RADIUS, rim_pts) / sigma_rim)
        if focal_prior is not None:
            r.append([(x[6] - focal_prior[0]) / focal_prior[1]])
        if layout_prior and not fix_layout:
            for i, nm in enumerate(names):
                if nm in layout_prior:
                    mu, s = layout_prior[nm]
                    r.append([(x[7 + i] - mu) / s])
        return np.concatenate(r)

    # rotation parametrised by its axis-angle vector directly (fine away from |w| = pi)
    res = least_squares(resid, x0, loss="soft_l1", f_scale=2.0, x_scale="jac", max_nfev=2000)
    x = res.x
    J = res.jac
    m, n = J.shape
    chi2 = max(1.0, 2 * res.cost / max(m - n, 1))
    try:
        cov = chi2 * np.linalg.pinv(J.T @ J)
    except np.linalg.LinAlgError:
        cov = np.full((n, n), np.nan)
    cam = _cam(x, Wimg, Himg)
    lay = layout0 if fix_layout else x[7:10]
    X = layout_world(*lay, fracs)
    kp = float(np.sqrt(np.mean(np.sum((cam.project(X) - img_pts) ** 2, 1))))
    rr = (float(np.sqrt(np.mean(distance_to_projected_circle(cam, C.RIM_CENTER, C.RIM_EDGE_RADIUS, rim_pts) ** 2)))
          if len(rim_pts) else np.nan)
    return LayoutCalibration(cam, {"W": float(lay[0]), "Hh": float(lay[1]), "ztop": float(lay[2])}, kp, rr,
                             len(rim_pts), cov, focal_prior, rim_pts, img_pts, X)


def rim_edges(bg: np.ndarray, cam: Camera, band: float = 4.0, keep_px: float = 2.5) -> np.ndarray:
    """Sub-pixel Canny edges near the rim predicted by `cam` (core detector), filtered
    by geometric distance."""
    from ..vision.backboard import rim_edge_points
    Cimg = project_circle(cam.K, cam.R, cam.t, C.RIM_CENTER, C.RIM_EDGE_RADIUS)
    pts = rim_edge_points(bg, Cimg, band=band)
    if len(pts):
        pts = pts[distance_to_projected_circle(cam, C.RIM_CENTER, C.RIM_EDGE_RADIUS, pts) < keep_px]
    return pts


def fit_layout_multiview(views: list[dict], layout0=(1.70, 1.10, 3.90), sigma_kp=0.6, sigma_rim=0.7,
                         layout_prior=None):
    """Joint fit of ONE shared board layout (W, Hh, z_top) and one camera per view.

    views: dicts with keys img_pts, fracs, rim_pts, image_size, cam0, focal_prior (or None).
    Returns (list[LayoutCalibration], layout dict, layout sd dict).
    """
    nv = len(views)
    x0 = [np.asarray(layout0, float)]
    for v in views:
        c = v["cam0"]
        x0.append(np.concatenate([log_so3(c.R), c.t, [c.f]]))
    x0 = np.concatenate(x0)

    def unpack(x):
        return x[:3], [x[3 + 7 * i: 10 + 7 * i] for i in range(nv)]

    def resid(x):
        lay, cams = unpack(x)
        r = []
        for v, xc in zip(views, cams):
            W, H = v["image_size"]
            cam = _cam(xc, W, H)
            X = layout_world(*lay, v["fracs"])
            r.append(((cam.project(X) - np.asarray(v["img_pts"])) / sigma_kp).ravel())
            if v.get("rim_pts") is not None and len(v["rim_pts"]):
                r.append(distance_to_projected_circle(cam, C.RIM_CENTER, C.RIM_EDGE_RADIUS,
                                                      np.asarray(v["rim_pts"], float)) / sigma_rim)
            if v.get("focal_prior") is not None:
                mu, s = v["focal_prior"]
                r.append([(xc[6] - mu) / s])
        if layout_prior:
            for i, nm in enumerate(["W", "Hh", "ztop"]):
                if nm in layout_prior:
                    mu, s = layout_prior[nm]
                    r.append([(lay[i] - mu) / s])
        return np.concatenate(r)

    res = least_squares(resid, x0, loss="soft_l1", f_scale=2.0, x_scale="jac", max_nfev=5000)
    J = res.jac
    m, n = J.shape
    chi2 = max(1.0, 2 * res.cost / max(m - n, 1))
    cov = chi2 * np.linalg.pinv(J.T @ J)
    lay, cams = unpack(res.x)
    out = []
    for i, (v, xc) in enumerate(zip(views, cams)):
        W, H = v["image_size"]
        cam = _cam(xc, W, H)
        X = layout_world(*lay, v["fracs"])
        kp = float(np.sqrt(np.mean(np.sum((cam.project(X) - np.asarray(v["img_pts"])) ** 2, 1))))
        rp = np.asarray(v.get("rim_pts") if v.get("rim_pts") is not None else np.zeros((0, 2)), float)
        rr = (float(np.sqrt(np.mean(distance_to_projected_circle(cam, C.RIM_CENTER, C.RIM_EDGE_RADIUS, rp) ** 2)))
              if len(rp) else np.nan)
        idx = [0, 1, 2] + list(range(3 + 7 * i, 10 + 7 * i))
        ci = cov[np.ix_(idx, idx)]
        ci = ci[np.ix_([3, 4, 5, 6, 7, 8, 9, 0, 1, 2], [3, 4, 5, 6, 7, 8, 9, 0, 1, 2])]  # -> (w, t, f, W, Hh, ztop)
        out.append(LayoutCalibration(cam, {"W": float(lay[0]), "Hh": float(lay[1]), "ztop": float(lay[2])},
                                     kp, rr, len(rp), ci, v.get("focal_prior"), rp, np.asarray(v["img_pts"]), X))
    sd = np.sqrt(np.diag(cov)[:3])
    return out, {"W": float(lay[0]), "Hh": float(lay[1]), "ztop": float(lay[2])}, \
        {"W": float(sd[0]), "Hh": float(sd[1]), "ztop": float(sd[2])}
