r"""Shooter kinematics from 2-D keypoints: smoothing, joint angles, release.

Savitzky-Golay smoothing, derived.  Fit a degree-p polynomial by least squares
to a window of 2m+1 samples centred on each sample: with the Vandermonde matrix
A_{ij} = j_i^k  (j = -m..m, k = 0..p), the coefficients are  c = (A^T A)^{-1} A^T y.
The smoothed value is c_0 and the r-th derivative is r! c_r / dt^r, so each is
a fixed linear filter: the rows of the pseudo-inverse A^+ = (A^T A)^{-1} A^T.
SG preserves polynomial trends up to degree p exactly (unlike a moving
average, which flattens the peak of the release motion).

Joint angle at B between segments BA and BC (2-D, signed-free):
        angle = atan2(|BA x BC|, BA . BC)    in [0, pi],
numerically better than arccos of the normalised dot product near 0 and pi.

Release frame: the ball leaves the hand when the distance between the ball
centre and the shooting wrist starts to grow beyond the hand size; we take the
first frame after which  |b_k - w_k| > alpha * d_ball  for >= 3 frames, then
refine to sub-frame precision by linear interpolation of the distance curve.

Monocular 2-D angles are foreshortened: a segment of length L at angle psi to
the image plane appears with length L cos psi.  Release *height*, by
contrast, is taken from the metric 3-D ball trajectory at the release time.
"""
from __future__ import annotations

from math import factorial

import numpy as np

COCO_KEYPOINTS = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder",
                  "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip",
                  "l_knee", "r_knee", "l_ankle", "r_ankle"]
KP = {n: i for i, n in enumerate(COCO_KEYPOINTS)}


def savgol_coeffs(half_window: int, order: int, deriv: int = 0, dt: float = 1.0) -> np.ndarray:
    j = np.arange(-half_window, half_window + 1, dtype=float)
    A = np.vander(j, order + 1, increasing=True)
    pinv = np.linalg.pinv(A)
    return pinv[deriv] * factorial(deriv) / dt ** deriv


def savgol_filter(y: np.ndarray, half_window: int = 3, order: int = 2, deriv: int = 0, dt: float = 1.0) -> np.ndarray:
    """SG filter along axis 0 with polynomial-fit edge handling; NaNs are interpolated first."""
    y = np.asarray(y, float)
    flat = y.reshape(len(y), -1).copy()
    t = np.arange(len(y))
    for c in range(flat.shape[1]):
        ok = np.isfinite(flat[:, c])
        if ok.sum() >= 2 and not ok.all():
            flat[:, c] = np.interp(t, t[ok], flat[ok, c])
    h = half_window
    n = len(y)
    out = np.empty_like(flat)
    w = savgol_coeffs(h, order, deriv, dt)
    for i in range(n):
        if h <= i < n - h:
            out[i] = w @ flat[i - h:i + h + 1]
        else:  # fit the polynomial on the nearest full window and evaluate off-centre
            lo = min(max(i - h, 0), max(n - 2 * h - 1, 0))
            seg = flat[lo:lo + 2 * h + 1]
            jj = np.arange(len(seg)) - (i - lo)
            A = np.vander(jj.astype(float), min(order, len(seg) - 1) + 1, increasing=True)
            coef = np.linalg.lstsq(A, seg, rcond=None)[0]
            out[i] = coef[deriv] * factorial(deriv) / dt ** deriv if deriv < len(coef) else 0
    return out.reshape(y.shape)


def joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Angle ABC in degrees for arrays of points (..., 2) or (..., 3)."""
    ba, bc = a - b, c - b
    if ba.shape[-1] == 2:
        cross = np.abs(ba[..., 0] * bc[..., 1] - ba[..., 1] * bc[..., 0])
    else:
        cross = np.linalg.norm(np.cross(ba, bc), axis=-1)
    return np.degrees(np.arctan2(cross, np.sum(ba * bc, axis=-1)))


def shooting_side(kps: np.ndarray, ball: np.ndarray) -> str:
    """The wrist closer to the ball on average over the set-up phase."""
    dl = np.nanmean(np.linalg.norm(kps[:, KP["l_wrist"]] - ball, axis=1))
    dr = np.nanmean(np.linalg.norm(kps[:, KP["r_wrist"]] - ball, axis=1))
    return "r" if dr <= dl else "l"


def detect_release(kps: np.ndarray, ball: np.ndarray, ball_diam: np.ndarray, t: np.ndarray,
                   alpha: float = 1.0, persist: int = 4) -> float:
    """Release time: the LAST hand-off after which the ball stays more than
    alpha * d_ball away from BOTH wrists for `persist` frames (the guide hand
    also touches the ball, so we use the nearer wrist).  Frames with a missing
    ball are treated as unknown, never as a crossing."""
    dist = np.minimum(np.linalg.norm(ball - kps[:, KP["l_wrist"]], axis=1),
                      np.linalg.norm(ball - kps[:, KP["r_wrist"]], axis=1))
    thr = alpha * np.asarray(ball_diam, float)
    m = dist - thr                      # > 0 : ball clear of the hands
    ok = np.flatnonzero(np.isfinite(m))  # work on the observed frames only (gaps are unknown)
    mo, to = m[ok], np.asarray(t, float)[ok]
    found = float("nan")
    for i in range(1, len(mo) - persist + 1):
        if mo[i - 1] <= 0 and np.all(mo[i:i + persist] > 0):
            a = -mo[i - 1] / (mo[i] - mo[i - 1])
            found = float(to[i - 1] + a * (to[i] - to[i - 1]))
    return found


def shot_kinematics(kps: np.ndarray, t: np.ndarray, release_t: float, side: str = "r", dt: float | None = None) -> dict:
    """Elbow/knee angles at release, min knee angle (dip), and angular velocities."""
    dt = dt or float(np.median(np.diff(t)))
    k = kps.copy()
    k = savgol_filter(k, 3, 2)
    s = side
    elbow = joint_angle(k[:, KP[f"{s}_shoulder"]], k[:, KP[f"{s}_elbow"]], k[:, KP[f"{s}_wrist"]])
    knee = joint_angle(k[:, KP[f"{s}_hip"]], k[:, KP[f"{s}_knee"]], k[:, KP[f"{s}_ankle"]])
    d_elbow = savgol_filter(elbow, 3, 2, deriv=1, dt=dt)
    d_knee = savgol_filter(knee, 3, 2, deriv=1, dt=dt)
    i = int(np.clip(np.searchsorted(t, release_t), 0, len(t) - 1))
    pre = slice(0, i + 1)
    knee_min_i = int(np.nanargmin(knee[pre]))
    return {
        "elbow_at_release": float(elbow[i]), "knee_at_release": float(knee[i]),
        "elbow_ang_vel": float(d_elbow[i]), "knee_ang_vel": float(d_knee[i]),
        "knee_min": float(knee[knee_min_i]),
        "dip_to_release_s": float(release_t - t[knee_min_i]),
    }
