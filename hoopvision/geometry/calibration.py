r"""Single-view metric calibration from the backboard and rim.

Pipeline
--------
1. **Homography** backboard-plane -> image by normalised DLT inside RANSAC.
2. **Focal length from one homography.**  With square pixels, zero skew and the
   principal point (c_x, c_y) known (image centre), translate the image so the
   principal point is the origin; then K = diag(f, f, 1) and the image of the
   absolute conic is  omega = K^{-T} K^{-1} = diag(w, w, 1),  w = 1/f^2.
   Since H ~ K [r_1, r_3, t'] and r_1, r_3 are orthonormal,
        h_1^T omega h_2 = 0 ,        h_1^T omega h_1 = h_2^T omega h_2 ,
   both of the form  a w + b = 0 :
        a_1 = h11 h12 + h21 h22 ,            b_1 = h31 h32
        a_2 = h11^2 + h21^2 - h12^2 - h22^2 ,  b_2 = h31^2 - h32^2 ,
   so  w* = -(a_1 b_1 + a_2 b_2)/(a_1^2 + a_2^2)  (least squares).
   Degenerate when the backboard is fronto-parallel (h31 = h32 = 0): then
   perspective carries no information about f and we fall back to a prior.
3. **Pose from the homography.**  M = K^{-1} H = lambda^{-1}[r_1, r_3, b r_2 + t].
   lambda = 2/(|m_1| + |m_2|);  r_2 = r_3 x r_1;  project [r_1 r_2 r_3] to SO(3)
   (polar decomposition by SVD);  sign chosen so the board is in front.
4. **Bundle refinement** of (rotation, translation, f) by Levenberg-Marquardt,
   minimising keypoint reprojection error plus, optionally, the Sampson
   distance of detected rim-edge pixels to the projected rim conic
        C(theta) = H_rim^{-T} diag(1, 1, -R^2) H_rim^{-1} .
   The rim is *not* coplanar with the backboard, which breaks the residual
   planar ambiguities and makes f much better determined.
   **Multi-start**: LM is started from several focal lengths (IAC estimate,
   metadata prior, generic 0.75 W) x both planar poses; the start with the
   lowest final cost of the SAME objective wins (see `_multistart_refine`).

Also provided: general (non-planar) DLT for P with RQ decomposition into K R t,
and PnP with known intrinsics.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import constants as C
from ..optim.lm import levenberg_marquardt, numerical_jacobian
from .camera import Camera, pose_jacobian
from .conics import distance_to_projected_circle, project_circle, sampson_distance
from .homography import from_h, ransac_homography, to_h
from .lie import exp_so3, project_to_so3


# ---------------------------------------------------------------- focal length
def focal_from_homography(H: np.ndarray, cx: float, cy: float) -> float | None:
    T = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1.0]])
    Hc = T @ H
    Hc = Hc / np.linalg.norm(Hc[:, :2])
    h11, h12 = Hc[0, 0], Hc[0, 1]
    h21, h22 = Hc[1, 0], Hc[1, 1]
    h31, h32 = Hc[2, 0], Hc[2, 1]
    a = np.array([h11 * h12 + h21 * h22, h11 ** 2 + h21 ** 2 - h12 ** 2 - h22 ** 2])
    b = np.array([h31 * h32, h31 ** 2 - h32 ** 2])
    den = a @ a
    if den < 1e-18:
        return None
    w = -(a @ b) / den
    if w <= 0:
        return None
    return float(1.0 / np.sqrt(w))


# --------------------------------------------------------------- planar pose
def pose_from_plane_homography(H: np.ndarray, K: np.ndarray, plane_offset: float = C.BACKBOARD_Y):
    """Decompose the backboard homography (plane coords (x, z) at y = b)."""
    M = np.linalg.solve(K, H)
    lam = 2.0 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
    M = lam * M
    if M[2, 2] < 0:  # camera-frame z of the plane origin must be positive
        M = -M
    r1, r3 = M[:, 0], M[:, 1]
    r2 = np.cross(r3, r1)
    R = project_to_so3(np.column_stack([r1, r2, r3]))
    t = M[:, 2] - plane_offset * R[:, 1]
    return R, t


def flipped_planar_pose(R: np.ndarray, t: np.ndarray, plane_normal_w: np.ndarray, center_w: np.ndarray):
    r"""The second, mirror-image solution of planar pose under weak perspective.

    A small plane seen from afar is imaged (to first order) by an affine camera,
    under which the normal n and its reflection about the line of sight v,
        n' = 2 (n . v) v - n ,
    produce the same image (cf. IPPE, Collins & Bartoli 2014).  We rotate the
    board about its centre by the rotation taking n to n' (Rodrigues, axis
    n x n') and keep the centre's camera-frame position fixed:
        R' = R_{n->n'} R ,   t' = t + (R - R') X_c .
    """
    Xc = R @ center_w + t
    v = Xc / np.linalg.norm(Xc)
    n = R @ plane_normal_w
    n2 = 2 * (n @ v) * v - n
    ax = np.cross(n, n2)
    s_, c_ = np.linalg.norm(ax), float(n @ n2)
    if s_ < 1e-12:
        return R.copy(), t.copy()
    Rf = exp_so3(ax / s_ * np.arctan2(s_, c_))
    R2 = Rf @ R
    return R2, t + (R - R2) @ center_w


# -------------------------------------------------------------- general DLT
def rq(A: np.ndarray):
    """RQ decomposition A = R Q (R upper triangular with positive diagonal)."""
    P = np.flipud(np.eye(3))
    Q_, R_ = np.linalg.qr((P @ A).T)
    R = P @ R_.T @ P
    Q = P @ Q_.T
    S = np.diag(np.sign(np.diag(R)))
    return R @ S, S @ Q


def dlt_projection_matrix(X: np.ndarray, x: np.ndarray) -> np.ndarray:
    """P (3x4) from >= 6 non-coplanar 3-D/2-D correspondences, Hartley-normalised."""
    mu3 = X.mean(0)
    s3 = np.sqrt(3) / np.linalg.norm(X - mu3, axis=1).mean()
    U = np.diag([s3, s3, s3, 1.0])
    U[:3, 3] = -s3 * mu3
    mu2 = x.mean(0)
    s2 = np.sqrt(2) / np.linalg.norm(x - mu2, axis=1).mean()
    T = np.array([[s2, 0, -s2 * mu2[0]], [0, s2, -s2 * mu2[1]], [0, 0, 1]])
    Xn = to_h(X) @ U.T
    xn = to_h(x) @ T.T
    A = []
    for Xi, (u, v, w) in zip(Xn, xn):
        A.append(np.concatenate([np.zeros(4), -w * Xi, v * Xi]))
        A.append(np.concatenate([w * Xi, np.zeros(4), -u * Xi]))
    _, _, Vt = np.linalg.svd(np.asarray(A))
    Pn = Vt[-1].reshape(3, 4)
    return np.linalg.inv(T) @ Pn @ U


def decompose_projection(P: np.ndarray):
    """P = K [R | t]  via RQ on the left 3x3 block."""
    Kr, R = rq(P[:, :3])
    if np.linalg.det(R) < 0:
        R, P = -R, -P
        Kr, R = rq(P[:, :3])
    t = np.linalg.solve(Kr, P[:, 3])
    return Kr / Kr[2, 2], R, t


# ------------------------------------------------------------- refinement
@dataclass
class CalibrationResult:
    camera: Camera
    reproj_rmse: float
    rim_rmse: float | None
    covariance: np.ndarray         # covariance of (dw, dt, f)
    inliers: np.ndarray
    focal_init: float | None

    @property
    def plausible(self) -> bool:
        """Physical sanity: camera on the court side of the board, at a sane
        height and range, with a sane field of view and a small reprojection error."""
        Cc = self.camera.center
        hfov = 2 * np.degrees(np.arctan(self.camera.width / (2 * self.camera.f)))
        return bool(Cc[1] > C.BACKBOARD_Y + 0.5 and 0.1 < Cc[2] < 8.0 and np.linalg.norm(Cc[:2]) < 40
                    and 20 < hfov < 120 and self.reproj_rmse < 3.0)


def _retract(x, dx):
    """x = (w, t, f): rotation stored as a matrix inside a closure -- we use an
    axis-angle vector but update it through the group (left multiplication)."""
    from .lie import log_so3
    R = exp_so3(dx[:3]) @ exp_so3(x[:3])
    return np.concatenate([log_so3(R), x[3:6] + dx[3:6], x[6:] + dx[6:]])


def refine_camera(cam: Camera, world_pts: np.ndarray, img_pts: np.ndarray,
                  rim_edge_pts: np.ndarray | None = None, refine_focal: bool = True,
                  sigma_kp: float = 1.0, sigma_rim: float = 1.0,
                  loss: str = "huber", focal_prior: tuple[float, float] | None = None) -> tuple[Camera, "LMResult"]:
    """LM refinement.  `focal_prior = (f_mu, f_sigma)` adds the Gaussian
    pseudo-observation (f - f_mu)/f_sigma, e.g. from the video's 35 mm-equivalent
    focal length metadata (see hoopvision.calib_tools.focal_prior_from_metadata:
    f_px = f_35mm * diag_px / 43.27 mm, the 35 mm-equivalent being defined on the
    full-frame DIAGONAL)."""
    cx, cy = cam.K[0, 2], cam.K[1, 2]

    def make_cam(x):
        f = x[6] if refine_focal else cam.f
        return Camera(Camera.intrinsics(f, cx, cy), exp_so3(x[:3]), x[3:6], cam.width, cam.height)

    def resid_rim(x):
        c = make_cam(x)
        return distance_to_projected_circle(c, C.RIM_CENTER, C.RIM_EDGE_RADIUS, rim_edge_pts) / sigma_rim

    def resid(x):
        c = make_cam(x)
        r = ((c.project(world_pts) - img_pts) / sigma_kp).ravel()
        if rim_edge_pts is not None:
            r = np.concatenate([r, resid_rim(x)])
        if focal_prior is not None and refine_focal:
            r = np.append(r, (x[6] - focal_prior[0]) / focal_prior[1])
        return r

    def jac(x):
        c = make_cam(x)
        _, J = pose_jacobian(c, world_pts, with_focal=True)
        J = J.reshape(-1, 7) / sigma_kp
        if not refine_focal:
            J = J[:, :6]
        if rim_edge_pts is not None:
            Jr = numerical_jacobian(resid_rim, x, eps=1e-6, retract=_retract)
            J = np.vstack([J, Jr])
        if focal_prior is not None and refine_focal:
            row = np.zeros((1, J.shape[1]))
            row[0, 6] = 1.0 / focal_prior[1]
            J = np.vstack([J, row])
        return J

    from .lie import log_so3
    x0 = np.concatenate([log_so3(cam.R), cam.t] + ([[cam.f]] if refine_focal else []))
    res = levenberg_marquardt(resid, x0, jac, retract=_retract, max_iters=100, loss=loss, loss_scale=3.0)
    return make_cam(res.x), res


def _multistart_refine(H, f0, f_iac, focal, focal_prior, refine_focal, world, img, rim_edge_pts, W, Hh, cam_raw):
    r"""Multi-start LM refinement of (R, t, f).

    The focal length is the poorly-conditioned parameter: for a small or
    nearly fronto-parallel board the IAC estimate (focal_from_homography) is
    noisy or undefined, and the planar pose has a two-fold (weak-perspective)
    ambiguity.  We therefore start LM from every combination of
        f_start in {f0 (chosen as before), f_IAC, f_prior_mu, 0.75 W}  (deduplicated within 3 %)
        pose    in {pose from H with K(f_start), its mirrored planar pose}
    and keep the solution with the lowest final robust cost  F = 1/2 sum rho(r^2)
    (keypoints [+ rim] [+ focal prior], i.e. the same objective for every start,
    so costs are comparable).  Starts whose camera ends up behind the board
    plane (C_y <= board y) are discarded: the board is detected from its front.
    The first start reproduces the previous single-start behaviour exactly, so
    the result can only improve the objective.
    """
    cx, cy = W / 2.0, Hh / 2.0
    center_w = np.array([0.0, C.BACKBOARD_Y, C.BACKBOARD_BOTTOM + C.BACKBOARD_HEIGHT / 2])
    starts = [f0]
    if focal is None:
        for fc in (f_iac, None if focal_prior is None else focal_prior[0], 0.75 * W):
            if fc is not None and 0.2 * W < fc < 5 * W and all(abs(fc / s - 1) > 0.03 for s in starts):
                starts.append(fc)
    rf = refine_focal and (focal is None or rim_edge_pts is not None)
    best = None
    for fs in starts:
        K = Camera.intrinsics(fs, cx, cy)
        R, t = pose_from_plane_homography(H, K)
        R2, t2 = flipped_planar_pose(R, t, np.array([0.0, 1.0, 0.0]), center_w)
        for Rc, tc in ((R, t), (R2, t2)):
            cand = Camera(K.copy(), Rc, tc, W, Hh)
            if not np.all(cand.to_camera(world)[:, 2] > 0):
                continue
            try:
                cm, res = refine_camera(cand, world, img, None, refine_focal=rf, focal_prior=focal_prior)
                if rim_edge_pts is not None:  # stage 2: add the rim from the keypoint-only optimum
                    cm, res = refine_camera(cm, world, img, rim_edge_pts, refine_focal=rf, focal_prior=focal_prior)
            except (np.linalg.LinAlgError, ValueError):
                continue
            if not (np.isfinite(res.cost) and cm.f > 0):
                continue
            front = cm.center[1] > C.BACKBOARD_Y
            key = (not front, res.cost)
            if best is None or key < best[0]:
                best = (key, cm, res)
    if best is None:  # no start puts the board in front: return the raw estimate,
        return cam_raw, np.full((7, 7), np.nan)  # which `plausible` will reject downstream
    return best[1], best[2].covariance()


def calibrate_from_backboard(img_pts: np.ndarray, image_size: tuple[int, int],
                             plane_pts: np.ndarray | None = None,
                             rim_edge_pts: np.ndarray | None = None,
                             focal: float | None = None,
                             refine_focal: bool = True,
                             ransac_threshold: float = 4.0,
                             use_refinement: bool = True,
                             focal_prior: tuple[float, float] | None = None) -> CalibrationResult:
    """Full single-view calibration from backboard keypoints (+ rim edge pixels).

    img_pts   : (N, 2) detected keypoints, ordered as `plane_pts`
    plane_pts : (N, 2) backboard-plane coordinates (x, z); default = the 8 detectable keypoints
    """
    W, Hh = image_size
    plane_pts = C.backboard_keypoints_plane() if plane_pts is None else plane_pts
    valid = np.all(np.isfinite(img_pts), axis=1)
    src, dst = plane_pts[valid], img_pts[valid]
    H, rr = ransac_homography(src, dst, threshold=ransac_threshold)
    inliers = np.zeros(len(img_pts), bool)
    inliers[np.flatnonzero(valid)[rr.inliers]] = True

    cx, cy = W / 2.0, Hh / 2.0
    world = np.column_stack([src[:, 0], np.full(len(src), C.BACKBOARD_Y), src[:, 1]])
    inl = rr.inliers
    f_iac = focal_from_homography(H, cx, cy) if focal is None else focal
    f0 = f_iac
    f_prior = 0.75 * W  # ~67 deg horizontal FOV, typical smartphone main camera
    if focal_prior is not None and (f0 is None or abs(f0 / focal_prior[0] - 1) > 4 * focal_prior[1] / focal_prior[0]):
        f0 = focal_prior[0]  # the homography estimate is implausible under the prior
    if f0 is None or not (0.2 * W < f0 < 5 * W):
        f0 = f_prior
    K = Camera.intrinsics(f0, cx, cy)
    R, t = pose_from_plane_homography(H, K)
    cam = Camera(K, R, t, W, Hh)

    if use_refinement:
        cam, cov = _multistart_refine(H, f0, f_iac, focal, focal_prior, refine_focal, world[inl], dst[inl],
                                      rim_edge_pts, W, Hh, cam)
    else:
        cov = np.full((7, 7), np.nan)
    e = np.linalg.norm(cam.project(world[inl]) - dst[inl], axis=1)
    rim_rmse = None
    if rim_edge_pts is not None:
        rim_rmse = float(np.sqrt(np.mean(distance_to_projected_circle(cam, C.RIM_CENTER, C.RIM_EDGE_RADIUS, rim_edge_pts) ** 2)))
    return CalibrationResult(cam, float(np.sqrt(np.mean(e ** 2))), rim_rmse, cov, inliers, f0)


def pnp_known_K(world_pts: np.ndarray, img_pts: np.ndarray, K: np.ndarray,
                width: int = 1920, height: int = 1080) -> Camera:
    """Perspective-n-Point with known K: linear initialisation (planar homography
    if the points are coplanar, DLT otherwise) followed by LM on reprojection error."""
    X = np.asarray(world_pts, float)
    Xc = X - X.mean(0)
    sv = np.linalg.svd(Xc, compute_uv=False)
    if sv[2] < 1e-6 * sv[0]:  # coplanar: express in plane basis
        _, _, Vt = np.linalg.svd(Xc)
        e1, e2, n = Vt
        o = X.mean(0)
        s = np.column_stack([Xc @ e1, Xc @ e2])
        from .homography import dlt_homography
        Hp = dlt_homography(s, img_pts)
        M = np.linalg.solve(K, Hp)
        lam = 2 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
        M *= lam
        if M[2, 2] < 0:
            M = -M
        Rp = project_to_so3(np.column_stack([M[:, 0], M[:, 1], np.cross(M[:, 0], M[:, 1])]))
        B = np.column_stack([e1, e2, np.cross(e1, e2)])  # plane basis -> world
        R = Rp @ B.T
        t = M[:, 2] - R @ o
    else:
        P = np.linalg.solve(K, dlt_projection_matrix(X, img_pts))
        s = np.cbrt(np.linalg.det(P[:, :3]))
        P = P / s
        R = project_to_so3(P[:, :3])
        t = P[:, 3]
    cam = Camera(K.copy(), R, t, width, height)
    cam, _ = refine_camera(cam, X, img_pts, refine_focal=False, loss="l2")
    return cam
