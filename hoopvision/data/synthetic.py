r"""Synthetic shots with exact ground truth: camera, shooter, ball, skeleton.

Everything the real pipeline estimates is known here, so every stage can be
validated quantitatively (calibration error, 3-D error, entry-angle error,
make/miss calibration) before touching real video.

Shot model.  For a shooter at court position s and release point x_r, the
intended launch v* is found with the drag-aware shooting method (aim at the
rim centre with a preferred entry angle).  Execution noise is applied in
spherical coordinates around v*:
        |v| <- |v*| (1 + eps_s),   azimuth += eps_a,   elevation += eps_e,
with (eps_s, eps_a, eps_e) ~ N(0, diag(sigma_s^2, sigma_a^2, sigma_e^2)) per-shooter
"skill" parameters.  Outcome comes from the rigid-body simulator with rim and
backboard collisions, so near-misses, rim-ins and rim-outs occur naturally.

Pre-release ball path: a cubic Hermite curve from the "set point" (in front of
the chest) to the release point that matches the release velocity, so the
motion is C1 continuous at release, as in real shots.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import constants as C
from ..geometry.camera import Camera
from ..geometry.lie import look_at
from ..physics.dynamics import aim_with_drag, simulate_shot
from ..pose.kinematics import KP


@dataclass
class ShooterProfile:
    name: str = "player"
    height: float = 1.85
    release_height: float = 2.35
    entry_angle: float = 46.0
    sigma_speed: float = 0.012
    sigma_azimuth_deg: float = 0.9
    sigma_elev_deg: float = 0.9
    handed: str = "r"


@dataclass
class ShotGT:
    times: np.ndarray            # frame timestamps [s], release at t = 0
    ball: np.ndarray             # (T,3) ball centre in world
    release_index: int
    release_point: np.ndarray
    release_velocity: np.ndarray
    made: bool
    swish: bool
    shooter_pos: np.ndarray
    skeleton: np.ndarray         # (T,17,3)
    profile: ShooterProfile
    rim_hits: int = 0
    meta: dict = field(default_factory=dict)


def hermite(p0, v0, p1, v1, T, s):
    """Cubic Hermite on [0, T] at fractions s in [0,1]."""
    s = np.asarray(s)[:, None]
    h00, h10, h01, h11 = 2*s**3-3*s**2+1, s**3-2*s**2+s, -2*s**3+3*s**2, s**3-s**2
    return h00 * p0 + h10 * T * v0 + h01 * p1 + h11 * T * v1


def sample_shooter_position(rng, r_range=(1.5, 7.5), max_angle_deg=75):
    r = rng.uniform(*r_range)
    a = np.radians(rng.uniform(-max_angle_deg, max_angle_deg))
    return np.array([r * np.sin(a), r * np.cos(a), 0.0])


def sample_shot(rng, profile: ShooterProfile, shooter_pos=None, fps=60.0, pre=0.55, post_max=2.2) -> ShotGT:
    s = sample_shooter_position(rng) if shooter_pos is None else np.asarray(shooter_pos, float)
    to_rim = C.RIM_CENTER[:2] - s[:2]
    dist = np.linalg.norm(to_rim)
    fwd = np.r_[to_rim / dist, 0]
    right = np.cross(fwd, [0, 0, 1])
    hand_off = 0.18 if profile.handed == "r" else -0.18
    x_r = s + 0.25 * fwd + hand_off * right + np.array([0, 0, profile.release_height + rng.normal(0, 0.03)])
    angle = profile.entry_angle + rng.normal(0, 1.5)
    v_star = aim_with_drag(x_r, C.RIM_CENTER, angle)
    sp = np.linalg.norm(v_star) * (1 + rng.normal(0, profile.sigma_speed))
    az = np.arctan2(v_star[1], v_star[0]) + np.radians(rng.normal(0, profile.sigma_azimuth_deg))
    el = np.arcsin(v_star[2] / np.linalg.norm(v_star)) + np.radians(rng.normal(0, profile.sigma_elev_deg))
    v = sp * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])

    out = simulate_shot(x_r, v)
    # resample flight at frame times (release at t=0, random sub-frame phase)
    phase = rng.uniform(0, 1 / fps)
    t_post = np.arange(phase, min(out.times[-1], post_max), 1 / fps)
    t_pre = np.arange(phase - 1 / fps, -pre, -1 / fps)[::-1]
    flight = np.column_stack([np.interp(t_post, out.times, out.positions[:, j]) for j in range(3)])
    set_point = s + 0.3 * fwd + 0.5 * hand_off * right + np.array([0, 0, 0.62 * profile.height])
    ss = (t_pre + pre) / pre
    pre_path = hermite(set_point, np.array([0, 0, 0.5]), x_r, v, pre, ss)
    times = np.concatenate([t_pre, t_post])
    ball = np.vstack([pre_path, flight])
    skel = animate_skeleton(times, s, fwd, profile, ball, len(t_pre))
    return ShotGT(times, ball, len(t_pre), x_r, v, out.made, out.swish, s, skel, profile, out.n_rim_hits,
                  {"aim_angle": angle, "distance": dist})


def animate_skeleton(times, s, fwd, prof: ShooterProfile, ball, i_rel) -> np.ndarray:
    """A simple, smooth shooting motion: knee dip -> extension (jump) -> arm
    extension, with the shooting wrist attached to the ball until release."""
    H = prof.height
    right = np.cross(fwd, [0, 0, 1])
    up = np.array([0, 0, 1.0])
    T = len(times)
    K = np.zeros((T, 17, 3))
    for k, t in enumerate(times):
        # knee flexion: dip around t = -0.35 s, extended & airborne by release
        dip = np.exp(-0.5 * ((t + 0.33) / 0.10) ** 2)
        jump = 0.12 * np.exp(-0.5 * (t / 0.14) ** 2)
        hip_h = 0.53 * H - 0.12 * dip + jump
        knee_h = 0.28 * H - 0.02 * dip + jump
        base = s + jump * up
        hip_c = s + hip_h * up
        sh_c = s + (0.82 * H - 0.08 * dip + jump) * up
        for side, sg in (("l", -1), ("r", 1)):
            o = sg * right
            K[k, KP[f"{side}_hip"]] = hip_c + 0.1 * o
            K[k, KP[f"{side}_knee"]] = s + knee_h * up + 0.1 * o + 0.09 * dip * fwd
            K[k, KP[f"{side}_ankle"]] = base + 0.06 * up + 0.1 * o
            K[k, KP[f"{side}_shoulder"]] = sh_c + 0.19 * o
        head = sh_c + 0.12 * H * up
        K[k, KP["nose"]] = head + 0.08 * fwd
        for n, dx in (("l_eye", -0.03), ("r_eye", 0.03), ("l_ear", -0.07), ("r_ear", 0.07)):
            K[k, KP[n]] = head + 0.05 * fwd + dx * right + 0.02 * up
        sh = prof.handed
        guide = "l" if sh == "r" else "r"
        if k <= i_rel:
            wrist = ball[k] - 0.10 * fwd - 0.05 * up
            gwrist = ball[k] + (0.13 if sh == "r" else -0.13) * -right
        else:  # follow-through: arm extended up-forward, wrist "snapped"
            tt = times[k]
            ext = K[k, KP[f"{sh}_shoulder"]] + 0.62 * (0.55 * fwd + 0.83 * up)
            wrist = ext + 0.05 * np.exp(-tt / 0.2) * up
            gwrist = K[k, KP[f"{guide}_shoulder"]] + 0.5 * (0.5 * fwd + 0.7 * up)
        for side, w in ((sh, wrist), (guide, gwrist)):
            shp = K[k, KP[f"{side}_shoulder"]]
            mid = 0.5 * (shp + w)
            L = 0.30
            half = np.linalg.norm(w - shp) / 2
            bend = np.sqrt(max(L * L - half * half, 0.0))
            out = -(1 if side == "r" else -1) * right * 0.4 + fwd * 0.2 - up * 0.6
            out -= (out @ (w - shp)) / max((w - shp) @ (w - shp), 1e-9) * (w - shp)
            out /= max(np.linalg.norm(out), 1e-9)
            K[k, KP[f"{side}_elbow"]] = mid + bend * out
            K[k, KP[f"{side}_wrist"]] = w
    return K


def sample_camera(rng, width=1280, height=720, shooter_pos=None, max_tries=200) -> Camera:
    """Tripod phone on the sideline-ish, 5-11 m from the rim, with the backboard,
    the shooter and the whole arc in view."""
    from ..constants import backboard_points_world
    for _ in range(max_tries):
        az = np.radians(rng.uniform(25, 80) * rng.choice([-1, 1]))
        r = rng.uniform(6.0, 11.0)
        eye = np.array([r * np.sin(az), r * np.cos(az) - 0.5, rng.uniform(1.1, 1.7)])
        hfov = np.radians(rng.uniform(62, 74))
        f = width / 2 / np.tan(hfov / 2)
        mid = C.RIM_CENTER.copy() if shooter_pos is None else 0.5 * (C.RIM_CENTER + shooter_pos + [0, 0, 1.6])
        target = mid + rng.normal(0, 0.2, 3)
        R, t = look_at(eye, target)
        cam = Camera(Camera.intrinsics(f, width / 2, height / 2), R, t, width, height)
        pts = [backboard_points_world(), C.rim_points_world(16)]
        if shooter_pos is not None:
            pts.append(np.array([shooter_pos, shooter_pos + [0, 0, 3.0]]))
        P = np.vstack(pts)
        uv, Z = cam.project(P, return_depth=True)
        m = 30
        if np.all(Z > 0.5) and np.all((uv[:, 0] > m) & (uv[:, 0] < width - m) & (uv[:, 1] > m) & (uv[:, 1] < height - m)):
            return cam
    raise RuntimeError("could not place camera")


def camera_sees(cam: Camera, X: np.ndarray, margin=0) -> np.ndarray:
    uv, Z = cam.project(X, return_depth=True)
    return (Z > 0) & (uv[:, 0] >= -margin) & (uv[:, 0] < cam.width + margin) & (uv[:, 1] >= -margin) & (uv[:, 1] < cam.height + margin)
