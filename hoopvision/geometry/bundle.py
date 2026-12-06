r"""Session bundle adjustment: one camera, many shots, gravity as a calibration target.

Motivation.  Calibrating from a small, distant backboard leaves a nearly
unobservable direction: scaling the focal length f and the camera distance Z
together leaves the board's image almost unchanged (weak perspective).  Every
ball flight, however, carries an *independent* metric scale: its acceleration
is g = 9.81 m/s^2.  A tripod session shares one camera across N shots, so we
estimate the camera c = (pose, f) jointly with all N trajectories theta_j:

    min_{c, theta_1..N}   sum_k rho(|pi_c(B_k) - b_k|^2 / s_kp^2)              board keypoints
                       +  sum_r rho(d_S(e_r ; C_rim(c))^2 / s_rim^2)          rim edge pixels
                       +  sum_j sum_i rho(|pi_c(X_j(t_ij; theta_j)) - x_ij|^2 / s_px^2)   ball
                       +  sum_j sum_i ((f D / Z_ij - d_ij) / s_d)^2                apparent size

X_j(t; theta_j) follows the drag ODE; its Jacobian is the state-transition
matrix Phi (physics.drag_fit), the camera Jacobian is pose_jacobian.

Sparsity and the Schur complement.  Shot parameters only interact through the
camera, so the (damped) normal equations have the arrow-head structure

    [ U      W_1 ... W_N ] [dc     ]   [-g_c    ]
    [ W_1^T  V_1         ] [dth_1  ] = [-g_1    ]
    [  ...        ...    ] [ ...   ]   [ ...    ]
    [ W_N^T          V_N ] [dth_N  ]   [-g_N    ]

with V_j (6x6) block-diagonal.  Eliminating the shots gives the reduced
camera system (Schur complement of the V block)

    (U - sum_j W_j V_j^{-1} W_j^T) dc = -g_c + sum_j W_j V_j^{-1} g_j ,

a 7x7 solve regardless of N, followed by back-substitution
    dth_j = V_j^{-1} (-g_j - W_j^T dc).
Cost: O(N) instead of O((7 + 6N)^3).  Levenberg damping is applied to U and to
each V_j (Marquardt scaling), robust losses via IRLS weights.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import constants as C
from ..optim.lm import numerical_jacobian
from ..physics.drag_fit import integrate_sensitivity
from .camera import Camera, pose_jacobian
from .conics import distance_to_projected_circle
from .lie import exp_so3, log_so3


@dataclass
class ShotObs:
    uv: np.ndarray       # (n,2)
    t: np.ndarray        # (n,)
    diam: np.ndarray | None
    theta0: np.ndarray   # initial (p0, v0) at t_ref
    t_ref: float


@dataclass
class BundleResult:
    camera: Camera
    thetas: list[np.ndarray]
    cost: float
    n_iters: int
    cam_cov: np.ndarray


def _huber_w(r, k):
    a = np.abs(r)
    return np.where(a <= k, 1.0, k / np.maximum(a, 1e-12))


def _retract_cam(c, dc):
    R = exp_so3(dc[:3]) @ exp_so3(c[:3])
    return np.concatenate([log_so3(R), c[3:6] + dc[3:6], [c[6] + dc[6]]])


def bundle_adjust_session(cam0: Camera, kp_img, kp_world, shots: list[ShotObs], rim_pts=None,
                          s_kp=1.0, s_rim=1.0, s_px=1.5, s_d=1.5, k_drag=C.DRAG_K,
                          iters=30, huber=3.0, verbose=False,
                          focal_prior: tuple[float, float] | None = None) -> BundleResult:
    W_, H_ = cam0.width, cam0.height
    cx, cy = cam0.K[0, 2], cam0.K[1, 2]
    rim_r = C.RIM_EDGE_RADIUS

    def mk(c):
        return Camera(Camera.intrinsics(c[6], cx, cy), exp_so3(c[:3]), c[3:6], W_, H_)

    def rim_res(c):
        return distance_to_projected_circle(mk(c), C.RIM_CENTER, rim_r, rim_pts) / s_rim

    def shot_terms(cm, sh, th):
        taus = sh.t - sh.t_ref
        X, _, Phi = integrate_sensitivity(th, taus, k_drag)
        uv, Jc = pose_jacobian(cm, X, with_focal=True)              # (n,2,7)
        _, Jx = cm.project_jacobian(X)                               # (n,2,3)
        Jt = np.einsum("nij,njk->nik", Jx, Phi[:, :3, :])            # (n,2,6)
        r = ((uv - sh.uv) / s_px).ravel()
        Jc = Jc.reshape(-1, 7) / s_px
        Jt = Jt.reshape(-1, 6) / s_px
        if sh.diam is not None:
            ok = np.isfinite(sh.diam)
            Zc = cm.to_camera(X)[:, 2]
            f = cm.f
            rd = (f * C.BALL_DIAMETER / Zc - sh.diam) / s_d
            # d(fD/Z)/dZ = -fD/Z^2 ; dZ/dc via pose (left perturbation): dZ/dw = -[R X]_x row 3, dZ/dt = e3
            RX = cm.to_camera(X) - cm.t
            dZdw = np.column_stack([RX[:, 1], -RX[:, 0], np.zeros(len(X))])   # third row of -[RX]_x
            dZ = np.hstack([dZdw, np.tile([0, 0, 1.0], (len(X), 1))])
            gZ = -(f * C.BALL_DIAMETER / Zc ** 2)[:, None]
            Jcd = np.hstack([gZ * dZ, (C.BALL_DIAMETER / Zc)[:, None]]) / s_d
            Jtd = gZ * np.einsum("j,njk->nk", cm.R[2], Phi[:, :3, :]) / s_d
            r = np.concatenate([r, rd[ok]])
            Jc = np.vstack([Jc, Jcd[ok]])
            Jt = np.vstack([Jt, Jtd[ok]])
        return r, Jc, Jt

    def total_cost(c, thetas):
        cm = mk(c)
        r = [((cm.project(kp_world) - kp_img) / s_kp).ravel()]
        if rim_pts is not None:
            r.append(rim_res(c))
        for sh, th in zip(shots, thetas):
            r.append(shot_terms(cm, sh, th)[0])
        r = np.concatenate(r)
        a = np.abs(r)
        prior = 0.0 if focal_prior is None else 0.5 * ((c[6] - focal_prior[0]) / focal_prior[1]) ** 2
        return float(np.sum(np.where(a <= huber, 0.5 * a * a, huber * a - 0.5 * huber * huber))) + prior

    c = np.concatenate([log_so3(cam0.R), cam0.t, [cam0.f]])
    thetas = [np.asarray(s.theta0, float).copy() for s in shots]
    F = total_cost(c, thetas)
    mu, nu = 1e-3, 2.0
    it = 0
    for it in range(1, iters + 1):
        cm = mk(c)
        # ---------------- camera-only blocks: keypoints + rim
        uvk, Jk = pose_jacobian(cm, kp_world, with_focal=True)
        rk = ((uvk - kp_img) / s_kp).ravel()
        Jk = Jk.reshape(-1, 7) / s_kp
        wk = _huber_w(rk, huber)
        U = (Jk * wk[:, None]).T @ Jk
        gc = (Jk * wk[:, None]).T @ rk
        if rim_pts is not None:
            rr = rim_res(c)
            Jr = numerical_jacobian(rim_res, c, eps=1e-6, retract=_retract_cam)
            wr = _huber_w(rr, huber)
            U += (Jr * wr[:, None]).T @ Jr
            gc += (Jr * wr[:, None]).T @ rr
        if focal_prior is not None:  # Gaussian prior on f (not robustified)
            U[6, 6] += 1.0 / focal_prior[1] ** 2
            gc[6] += (c[6] - focal_prior[0]) / focal_prior[1] ** 2
        # ---------------- shot blocks
        Vs, Ws, gs = [], [], []
        for sh, th in zip(shots, thetas):
            r, Jc, Jt = shot_terms(cm, sh, th)
            w = _huber_w(r, huber)
            U += (Jc * w[:, None]).T @ Jc
            gc += (Jc * w[:, None]).T @ r
            Vs.append((Jt * w[:, None]).T @ Jt)
            Ws.append((Jc * w[:, None]).T @ Jt)
            gs.append((Jt * w[:, None]).T @ r)
        if max(np.abs(gc).max(), max(np.abs(g).max() for g in gs) if gs else 0) < 1e-9:
            break
        while True:
            Ud = U + mu * np.diag(np.maximum(np.diag(U), 1e-9))
            S, b = Ud.copy(), -gc.copy()
            Vinv = []
            for V, Wm, g in zip(Vs, Ws, gs):
                Vi = np.linalg.inv(V + mu * np.diag(np.maximum(np.diag(V), 1e-9)))
                Vinv.append(Vi)
                S -= Wm @ Vi @ Wm.T          # Schur complement
                b += Wm @ Vi @ g
            dc = np.linalg.solve(S, b)
            dths = [Vi @ (-g - Wm.T @ dc) for Vi, Wm, g in zip(Vinv, Ws, gs)]
            c_new = _retract_cam(c, dc)
            th_new = [th + d for th, d in zip(thetas, dths)]
            F_new = total_cost(c_new, th_new)
            if F_new < F:
                rel = (F - F_new) / max(F, 1e-12)
                c, thetas, F = c_new, th_new, F_new
                mu = max(mu / 3, 1e-9)
                nu = 2.0
                break
            mu *= nu
            nu *= 2
            if mu > 1e12:
                rel = 0.0
                break
        if verbose:
            print(f"BA it {it}: cost {F:.3f}  f {c[6]:.1f}  mu {mu:.1e}")
        if rel < 1e-10:
            break
    # camera covariance from the reduced system at the optimum (Gauss-Newton)
    try:
        Sfin = U.copy()
        for V, Wm in zip(Vs, Ws):
            Sfin -= Wm @ np.linalg.inv(V) @ Wm.T
        cam_cov = np.linalg.inv(Sfin)
    except np.linalg.LinAlgError:
        cam_cov = np.full((7, 7), np.nan)
    return BundleResult(mk(c), thetas, F, it, cam_cov)
