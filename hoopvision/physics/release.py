r"""Pose-free release-time estimation (moved from hoopvision/app/shots.py so the
core pipeline can use it when no 2-D pose is available)."""
from __future__ import annotations

import numpy as np

from .. import constants as C
from ..geometry.camera import Camera
from .dynamics import rk4_step


def model_positions(theta: np.ndarray, t_ref: float, t: np.ndarray) -> np.ndarray:
    """World positions of the fitted drag model at times t."""
    return propagate_drag(theta, t_ref, t)[0]


def propagate_drag(theta: np.ndarray, t_ref: float, t: np.ndarray, h: float = 2e-3,
                   k: float = C.DRAG_K) -> tuple[np.ndarray, np.ndarray]:
    """Drag-ODE states at arbitrary times (before or after t_ref), by RK4 with step +-h."""
    t = np.atleast_1d(np.asarray(t, float))
    X = np.empty((len(t), 3))
    V = np.empty((len(t), 3))
    for i, ti in enumerate(t):
        x, v = theta[:3].astype(float).copy(), theta[3:].astype(float).copy()
        tau = ti - t_ref
        n = int(np.ceil(abs(tau) / h))
        if n:
            step = tau / n
            for _ in range(n):
                x, v = rk4_step(x, v, step, k)
        X[i], V[i] = x, v
    return X, V


def estimate_release(cam: Camera, uv: np.ndarray, diam: np.ndarray, times: np.ndarray, theta: np.ndarray,
                     t_ref: float, t_air: float, px_floor: float = 1.5, px_max: float = 40.0,
                     n_fit: int = 4) -> float:
    r"""Pose-free release time from the growth of the backward-extrapolation residual.

    The model (theta, t_ref) is fitted on frames that are surely airborne
    (t > t_air).  Extrapolated backward, it matches the ball until the
    release.  The hand-off is C1 (position and velocity continuous), so before
    release the deviation grows quadratically, e(t) ~ a (t_r - t)^2, and
    sqrt(e) is LINEAR in t with root t_r.

    Walk backward from t_air over tracked frames.  The last frame with
    e <= px_floor is the earliest free-flight frame t_good.  The next up to
    ``n_fit`` frames (e in (px_floor, px_max]) are fitted by a line in sqrt(e),
    and its root, clipped to [first deviating frame, t_air], is the release.
    The root may lie AFTER t_good: thanks to C1 continuity the last
    hand-held frames are still within px_floor of the arc.  With fewer than 2
    deviating frames, t_good is returned.  A floor of 1.5 px
    keeps the fit clear of pixel noise.
    """
    pre = np.flatnonzero(np.isfinite(uv[:, 0]) & (times < t_air))[::-1]   # walking backward
    if len(pre) == 0:
        return float(t_air)
    e = np.linalg.norm(cam.project(model_positions(theta, t_ref, times[pre])) - uv[pre], axis=1)
    t_good, dev, prev = float(t_air), [], None
    for j, k in enumerate(pre):
        if prev is not None and prev - k > 2:      # tracking gap: stop
            break
        prev = k
        if not dev and e[j] <= px_floor:
            t_good = float(times[k])
            continue
        if e[j] > px_max or len(dev) >= n_fit:
            break
        if dev and e[j] < e[dev[-1]]:              # must keep growing backward in time
            break
        dev.append(j)
    if len(dev) < 2:
        return t_good
    tt, ss = times[pre[dev]], np.sqrt(e[dev])
    slope, icpt = np.polyfit(tt, ss, 1)
    if slope >= 0:
        return t_good
    return float(np.clip(-icpt / slope, tt.max(), t_air))
