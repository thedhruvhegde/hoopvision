r"""Consistency statistics and plain-language coaching cues derived from them.

Every cue comes from a number shown in the report.  The physics is:

* **Effective hoop.**  Near the rim the ball travels in a straight line at entry
  angle theta below horizontal.  Seen along that line, the hoop is an
  ellipse with semi-axes R (lateral) and R sin(theta) (depth), so the ball's centre
  must satisfy |depth error| < R - r_b / sin(theta)  (``physics/rim.py``).  This
  depth tolerance grows with the arc.  At theta = 40 deg it is 4.3 cm, at 45 deg
  6.0 cm, at 50 deg 7.3 cm (R = 22.9 cm, r_b = 11.9 cm).  Below about 31 deg the ball
  cannot pass cleanly at all.

* **Error budget.**  Depth error at the rim is d = f(speed, elevation, ...).  The
  local sensitivities s_v = dd / d(ln |v|) (cm per 1 % of speed) and
  s_e = dd / d(elevation) (cm per degree) are computed per shot by finite
  differences of the drag-ODE rim crossing (``entry_drag``) at that shot's
  release state.  To first order, the depth scatter explained by speed is
  |s_v| sd(speed %) and by angle |s_e| sd(angle).  A depth sd larger than both
  points to the release point (height, distance) instead.

* The measured release-speed scatter includes measurement noise (single
  camera, about 0.3 m/s per shot on synthetic renders), while the depth scatter at
  the rim is measured far better (about 5 cm).  The budget is therefore stated as
  "your depth sd equals what a speed sd of X % (or an angle sd of Y deg) would
  produce", i.e. the release consistency you need, derived from the reliable
  quantity.  The measured release sds are reported next to it with that caveat.

* Rim-plane statistics exclude shots that travel within 25 deg of the line of
  sight (``shots.view_angle``), where single-view depth is poorly constrained.

* **Speed must scale with distance**, so speed "inconsistency" is measured as
  the sd of the residuals of a linear fit speed ~ a + b * distance.  The same is
  done for release angle (players flatten slightly from deep).  With fewer than
  5 shots or less than 1 m of distance spread, the plain sd is used.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import constants as C
from ..physics.drag_fit import entry_drag
from .shots import MIN_VIEW_ANGLE, ShotRecord


def depth_tolerance(theta_deg: float) -> float:
    """Clean-entry depth half-width R - r_b / sin(theta) [m] (negative = impossible)."""
    return float(C.RIM_RADIUS - C.BALL_RADIUS / np.sin(np.radians(theta_deg)))


LATERAL_TOLERANCE = C.RIM_RADIUS - C.BALL_RADIUS


@dataclass
class SessionStats:
    n_attempts: int = 0
    n_analyzed: int = 0
    n_labelled: int = 0
    n_rim_reliable: int = 0
    makes: int = 0
    fg_pct: float = np.nan
    mean_p_make: float = np.nan
    brier: float = np.nan
    values: dict = field(default_factory=dict)      # metric -> (mean, sd)
    speed_resid_sd_pct: float = np.nan
    angle_resid_sd: float = np.nan
    sens_speed_cm_per_pct: float = np.nan
    sens_angle_cm_per_deg: float = np.nan
    zones: dict = field(default_factory=dict)       # zone -> (makes, attempts)


def _ms(x) -> tuple[float, float]:
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    if len(x) == 0:
        return np.nan, np.nan
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else np.nan


def residual_sd(y: np.ndarray, x: np.ndarray, rel: bool = False) -> float:
    """sd of y after removing a linear trend in x (plain sd when x has little spread)."""
    ok = np.isfinite(y) & np.isfinite(x)
    y, x = y[ok], x[ok]
    if len(y) < 3:
        return np.nan
    if len(y) >= 5 and np.ptp(x) > 1.0:
        r = y - np.polyval(np.polyfit(x, y, 1), x)
        sd = float(np.sqrt(np.sum(r ** 2) / (len(y) - 2)))
    else:
        sd = float(np.std(y, ddof=1))
    return 100 * sd / float(np.mean(y)) if rel else sd


def release_velocity(s: ShotRecord) -> np.ndarray:
    """Release velocity reconstructed from speed, elevation and the azimuth toward the rim."""
    d = C.RIM_CENTER[:2] - np.array([s.release_x, s.release_y])
    az = np.arctan2(d[1], d[0])
    el = np.radians(s.release_angle)
    return s.release_speed * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])


def depth_sensitivities(s: ShotRecord) -> tuple[float, float]:
    """(cm of depth per 1 % speed, cm of depth per 1 deg elevation) by central differences."""
    x0 = np.array([s.release_x, s.release_y, s.release_height])
    v0 = release_velocity(s)

    def depth(scale=1.0, del_deg=0.0):
        sp = np.linalg.norm(v0) * scale
        az = np.arctan2(v0[1], v0[0])
        el = np.arcsin(v0[2] / np.linalg.norm(v0)) + np.radians(del_deg)
        v = sp * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        e, _ = entry_drag(np.r_[x0, v], with_clearance=False)
        # signed distance along the horizontal shot direction, rim-centred
        u = v0[:2] / np.linalg.norm(v0[:2])
        return (e.point[:2] - C.RIM_CENTER[:2]) @ u if e.reaches_rim else np.nan

    sv = 100 * (depth(1.01) - depth(0.99)) / 2
    se = 100 * (depth(del_deg=1.0) - depth(del_deg=-1.0)) / 2
    return float(sv), float(se)


def session_stats(shots: list[ShotRecord]) -> SessionStats:
    st = SessionStats(n_attempts=len(shots))
    ok = [s for s in shots if s.ok]
    st.n_analyzed = len(ok)
    lab = [s for s in ok if s.outcome in ("made", "missed")]
    st.n_labelled = len(lab)
    st.makes = sum(s.outcome == "made" for s in lab)
    st.fg_pct = 100 * st.makes / len(lab) if lab else np.nan
    pm = np.array([s.p_make for s in lab], float)
    y = np.array([s.outcome == "made" for s in lab], float)
    if len(lab) and np.isfinite(pm).any():
        m = np.isfinite(pm)
        st.mean_p_make = float(pm[m].mean())
        st.brier = float(np.mean((pm[m] - y[m]) ** 2))
    # rim-plane quantities only from shots whose geometry is well constrained (not along the line of sight)
    good = [s for s in ok if not (np.isfinite(s.view_angle) and s.view_angle < MIN_VIEW_ANGLE)]
    st.n_rim_reliable = len(good)
    for key in ("release_height", "release_speed", "release_angle", "apex", "shot_distance"):
        st.values[key] = _ms([getattr(s, key) for s in ok])
    for key in ("entry_angle", "entry_speed", "depth_err", "lateral_err", "entry_offset"):
        st.values[key] = _ms([getattr(s, key) for s in good])
    dist = np.array([s.shot_distance for s in ok], float)
    st.speed_resid_sd_pct = residual_sd(np.array([s.release_speed for s in ok], float), dist, rel=True)
    st.angle_resid_sd = residual_sd(np.array([s.release_angle for s in ok], float), dist)
    sens = [depth_sensitivities(s) for s in ok if s.reaches_rim and np.isfinite(s.release_speed)]
    if sens:
        sv, se = np.array(sens).T
        st.sens_speed_cm_per_pct = float(np.nanmedian(np.abs(sv)))
        st.sens_angle_cm_per_deg = float(np.nanmedian(np.abs(se)))
    for s in lab:
        m_, a_ = st.zones.get(s.zone, (0, 0))
        st.zones[s.zone] = (m_ + (s.outcome == "made"), a_ + 1)
    return st


@dataclass
class Cue:
    title: str
    text: str
    priority: int   # 1 = most important


def coaching_cues(st: SessionStats) -> list[Cue]:
    """Rules that turn the statistics into advice, ordered by priority."""
    cues: list[Cue] = []
    v = st.values
    d_mu, d_sd = v.get("depth_err", (np.nan, np.nan))
    l_mu, l_sd = v.get("lateral_err", (np.nan, np.nan))
    th_mu, th_sd = v.get("entry_angle", (np.nan, np.nan))
    if st.n_analyzed < 3 or not np.isfinite(d_sd):
        return [Cue("Not enough shots yet", "Fewer than 3 shots could be measured; take more shots for cues.", 1)]
    cm = 100.0
    # 1. miss direction
    ratio = d_sd / max(l_sd, 1e-3)
    if ratio > 1.5:
        cues.append(Cue("Distance control is your main error",
                        f"Your rim-plane misses are mostly short/long: depth sd {cm * d_sd:.0f} cm is {ratio:.1f}x "
                        f"your left/right sd {cm * l_sd:.0f} cm. Work on distance control: consistent leg drive "
                        f"and the same release speed for the same distance.", 1))
    elif ratio < 1 / 1.5:
        cues.append(Cue("Left/right alignment is your main error",
                        f"Your left/right sd {cm * l_sd:.0f} cm is {1 / ratio:.1f}x your depth sd {cm * d_sd:.0f} cm. "
                        f"Check alignment: square feet and shoulders to the rim, elbow under the ball, quiet guide hand.", 1))
    else:
        cues.append(Cue("Depth and direction errors are balanced",
                        f"Depth sd {cm * d_sd:.0f} cm vs left/right sd {cm * l_sd:.0f} cm. Neither dominates.", 3))
    # 2. systematic bias
    if np.isfinite(d_mu) and abs(d_mu) > 0.04 and abs(d_mu) > 0.5 * d_sd:
        side = "short" if d_mu < 0 else "long"
        tip = "use a little more legs / arc" if side == "short" else "soften the release / aim at the front of the rim"
        cues.append(Cue(f"You are consistently {side}",
                        f"On average the ball reaches the rim plane {cm * abs(d_mu):.0f} cm {side} of centre; {tip}.", 1))
    if np.isfinite(l_mu) and abs(l_mu) > 0.04 and abs(l_mu) > 0.5 * l_sd:
        side = "left" if l_mu > 0 else "right"
        cues.append(Cue(f"You drift {side}",
                        f"Average lateral miss {cm * abs(l_mu):.0f} cm to the {side}. Check your feet/shoulder "
                        f"alignment and the follow-through direction.", 2))
    # 3. entry angle and the effective hoop
    if np.isfinite(th_mu):
        tol_now = depth_tolerance(th_mu)
        if th_mu < 43:
            tol45 = depth_tolerance(45.0)
            cues.append(Cue("Flat arc",
                            f"Your mean entry angle is {th_mu:.0f} deg. The hoop looks smaller from a flat angle: "
                            f"a clean entry allows +-{cm * max(tol_now, 0):.1f} cm of depth error at {th_mu:.0f} deg but "
                            f"+-{cm * tol45:.1f} cm at 45 deg (R - r_b/sin theta). Shoot with more arc.", 1))
        elif th_mu > 52:
            cues.append(Cue("Very high arc",
                            f"Mean entry angle {th_mu:.0f} deg. The depth tolerance is already "
                            f"+-{cm * tol_now:.1f} cm, but a higher arc needs more speed and more time in the air, "
                            f"so speed errors are amplified. 45-50 deg is a good target.", 2))
        else:
            cues.append(Cue("Good arc",
                            f"Mean entry angle {th_mu:.0f} deg (clean-entry depth tolerance +-{cm * tol_now:.1f} cm).", 4))
    # 4. error budget: what release consistency the observed depth scatter corresponds to
    sv, se = st.sens_speed_cm_per_pct, st.sens_angle_cm_per_deg
    if np.isfinite(sv) and sv > 0:
        need_v = cm * d_sd / sv
        txt = (f"At your shots 1% of release speed moves the ball {sv:.0f} cm deep at the rim"
               + (f" and 1 deg of release angle moves it {se:.0f} cm" if np.isfinite(se) else "")
               + f". Your depth sd of {cm * d_sd:.0f} cm is what a {need_v:.1f}% speed sd"
               + (f" or a {cm * d_sd / se:.1f} deg angle sd" if np.isfinite(se) and se > 0 else "")
               + " would produce on its own.")
        if np.isfinite(st.speed_resid_sd_pct):
            txt += (f" Measured from the video: speed sd {st.speed_resid_sd_pct:.1f}% (after allowing for distance)"
                    + (f", angle sd {st.angle_resid_sd:.1f} deg" if np.isfinite(st.angle_resid_sd) else "")
                    + "; single-camera release values include measurement noise, so treat them as upper bounds.")
        txt += " Speed is the usual culprit: groove one leg drive for each distance."
        cues.append(Cue("What your depth scatter means for your release", txt, 2))
    # 5. release-point consistency
    h_mu, h_sd = v.get("release_height", (np.nan, np.nan))
    if np.isfinite(h_sd) and h_sd > 0.06:
        cues.append(Cue("Inconsistent release point",
                        f"Release height varies by {cm * h_sd:.0f} cm (sd). Use the same set point and jump.", 2))
    # 6. zones
    zs = [(z, m, a) for z, (m, a) in st.zones.items() if a >= 3 and z]
    if len(zs) >= 2:
        zs.sort(key=lambda t: t[1] / t[2])
        z, m, a = zs[0]
        zb, mb, ab = zs[-1]
        if mb / ab - m / a >= 0.25:
            cues.append(Cue("Weakest spot", f"{z}: {m}/{a} ({100 * m / a:.0f}%) vs your best, {zb}: "
                                            f"{mb}/{ab} ({100 * mb / ab:.0f}%). Spend extra reps there.", 3))
    cues.sort(key=lambda c: c.priority)
    return cues
