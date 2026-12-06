r"""After-the-fact make/miss label from the video, so the player never has to log makes.

Two independent kinds of evidence are combined.

1. Rim-plane geometry from the observed flight
   (``geometry_evidence``).  The drag-ODE fit on the WHOLE observed descent up
   to just before the rim (not the 0.2 s-early prediction) gives the rim-plane
   crossing point.  Its horizontal distance rho from the rim centre is accurate
   to a few cm.  Let R be the rim radius and r_b the ball radius.
       * no downward crossing of the rim plane          -> MISS (short / air ball)
       * rho > R + r_b + 4 cm  (cannot touch the rim)   -> MISS
       * inside the effective hoop shrunk by 2 cm  -> MAKE (clean entry):
         (e_depth / (R - r_b/sin(theta) - 2 cm))^2 + (e_lat / (R - r_b - 2 cm))^2 < 1.
         At flat entry angles the depth half-width is small, e.g. 2.5 cm at 41 deg.
       * otherwise the ball touches the rim, and physics alone cannot say
         whether it rattles in.  Fall through to (2).

2. Passage through the hoop in the image (``passage_evidence``).  Let E be
   the projected rim ellipse (the image of the circle z = h_rim, rho = R),
   v_bot its lowest image row, v_net the image row of the net bottom
   (0, 0, h_rim - 0.45 m) and d the ball's image diameter.  A made basket is a
   run of ball observations that
       (a) starts at or above v_bot, inside E's u-extent (widened by d/4),
       (b) descends to v_bot + max(1.5 d, 0.6 (v_net - v_bot)), i.e. well into
           the net, without an upward excursion of more than d (a rim-out
           bounces UP first),
       (c) stays inside the (widened) u-extent while passing the ring, i.e.
           above v_bot + d.  Below that the net may swing the ball sideways, and
       (c) is not applied there.
       (d) is at the rim's depth: the median apparent diameter during the
           passage implies a camera depth Z = s f D / d within
           R + r_b + 0.02 Z_rim of the rim centre's depth (a ball in the hoop is
           within R of the centre; a rim-out drops at least ~R + r_b away).  The scale s
           calibrates the size cue on this very shot: it is the median ratio
           of the fitted trajectory's depth to the size depth over the last
           0.35 s before the rim, which removes the detector's diameter bias
           (about 3 %, i.e. 0.3 m at 10 m).  This rejects
           a ball that falls in front of or behind the rim along the line of
           sight, which (c) alone cannot see.
   Rim-ins (bounce, then drop in) pass, because ANY qualifying run after the
   first rim-plane arrival counts.

If the shot travels nearly along the camera's line of sight
(``shots.view_angle`` < 25 deg), the fitted crossing point is poorly
constrained in depth.  Its geometric call is then demoted, and the image
passage decides.

Ball observations for (2) are re-associated from the raw per-frame
candidates.  The Kalman track is often lost at the rim collision, because a
constant-acceleration model cannot follow an impulse.  We start at the fitted
trajectory's predicted position just before the rim and follow the nearest
candidate frame by frame, with a gate that grows with the number of missed
frames.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import constants as C
from ..geometry.camera import Camera
from ..physics.rim import Entry

NET_DEPTH = 0.45
DEPTH_TOL = C.RIM_RADIUS + C.BALL_RADIUS   # [m], plus 2 % of the rim's camera depth (size-depth noise)


@dataclass
class OutcomeLabel:
    outcome: str                 # "made" | "missed" | "unknown"
    confidence: float            # 0..1, heuristic
    method: str                  # which evidence decided
    details: dict = field(default_factory=dict)

    @property
    def made(self) -> bool | None:
        return None if self.outcome == "unknown" else self.outcome == "made"


@dataclass
class RimImage:
    """Image-space geometry of the hoop for a given camera."""
    poly: np.ndarray       # (n,2) projected rim circle
    u_min: float
    u_max: float
    v_top: float
    v_bot: float
    v_net: float
    center: np.ndarray
    depth: float           # camera depth of the rim centre [m]

    @staticmethod
    def from_camera(cam: Camera, n: int = 72) -> "RimImage":
        pts = C.rim_points_world(n)
        uv = cam.project(pts)
        c = cam.project(C.RIM_CENTER[None])[0]
        net = cam.project(np.array([[0.0, 0.0, C.RIM_HEIGHT - NET_DEPTH]]))[0]
        Z = cam.to_camera(C.RIM_CENTER[None])[0, 2]
        return RimImage(uv, uv[:, 0].min(), uv[:, 0].max(), uv[:, 1].min(), uv[:, 1].max(), float(net[1]), c, float(Z))


# ---------------------------------------------------------------- evidence 1
def geometry_evidence(entry: Entry | None, inner_margin: float = 0.02,
                      outer_margin: float = 0.04) -> tuple[str | None, float, dict]:
    """Decision from the post-hoc rim-plane crossing; None when the ball touches the rim."""
    if entry is None:
        return None, 0.0, {"reason": "no trajectory"}
    if not entry.reaches_rim:
        return "missed", 0.9, {"reason": "never descends through the rim plane"}
    rho = float(np.hypot(*(entry.point[:2] - C.RIM_CENTER[:2])))
    d = {"rho_m": rho}
    if rho > C.RIM_RADIUS + C.BALL_RADIUS + outer_margin:
        return "missed", 0.9, {**d, "reason": "clear of the rim"}
    a_par = C.RIM_RADIUS - C.BALL_RADIUS / max(np.sin(np.radians(entry.angle_deg)), 1e-6) - inner_margin
    a_perp = C.RIM_RADIUS - C.BALL_RADIUS - inner_margin
    if a_par > 0 and (entry.depth_err / a_par) ** 2 + (entry.lateral_err / a_perp) ** 2 < 1:
        return "made", 0.85, {**d, "reason": "clean entry (effective hoop)"}
    return None, 0.0, {**d, "reason": "rim contact"}


# ---------------------------------------------------------------- evidence 2
def associate_after(cands: list, times: np.ndarray, k0: int, uv0: np.ndarray, d0: float,
                    max_miss: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Nearest-candidate association from frame k0, starting at pixel uv0.

    The gate is (2 + 1.5 * missed_frames) ball diameters around the last
    position plus the last displacement (constant-velocity prediction).
    Returns uv (T,2) and diameter (T,) with NaN where there was no match."""
    T = len(cands)
    uv = np.full((T, 2), np.nan)
    dd = np.full(T, np.nan)
    last, vel, miss = np.asarray(uv0, float), np.zeros(2), 0
    for k in range(k0, T):
        pred = last + vel * (miss + 1)
        best, bd = None, (2.0 + 1.5 * miss) * max(d0, 4.0)
        for det in cands[k]:
            dist = np.linalg.norm(det.center - pred)
            if dist < bd:
                best, bd = det, dist
        if best is None:
            miss += 1
            if miss > max_miss:
                break
            continue
        new = np.asarray(best.center, float)
        vel = (new - last) / (miss + 1)
        last, miss = new, 0
        uv[k], dd[k] = new, best.diameter
    return uv, dd


def passage_evidence(uv: np.ndarray, diam: np.ndarray, rim: RimImage, cam: Camera, k_from: int,
                     size_scale: float = 1.0, depth_tol: float = DEPTH_TOL) -> tuple[bool, dict]:
    """Tests (a)-(d) of the module docstring on the associated observations from frame k_from on."""
    idx = [k for k in range(k_from, len(uv)) if np.isfinite(uv[k, 0])]
    if len(idx) < 3:
        return False, {"reason": "ball lost after the rim", "n_after": len(idx)}
    dmed = float(np.nanmedian(diam[idx]))
    r_px = 0.5 * dmed
    lo, hi = rim.u_min - 0.5 * r_px, rim.u_max + 0.5 * r_px
    v_ring = rim.v_bot + dmed                                   # (c) applies above this row
    v_goal = rim.v_bot + max(1.5 * dmed, 0.6 * (rim.v_net - rim.v_bot))
    best: dict = {"reason": "no downward passage through the hoop", "n_after": len(idx)}
    skip_until = -1
    for s, ks in enumerate(idx):
        if ks <= skip_until:
            continue  # inside a descent already judged: sub-runs would only re-test it on fewer frames
        if uv[ks, 1] > rim.v_bot or not (lo <= uv[ks, 0] <= hi):
            continue  # (a) must start at/above the rim's lower edge, inside its span
        vmin = uv[ks, 1]
        run = [ks]
        for k in idx[s + 1:]:
            u, v = uv[k]
            if v < v_ring and not (lo <= u <= hi):   # (c)
                break
            if v < vmin - dmed:                     # (b) upward excursion -> bounced
                break
            vmin = min(vmin, v)
            run.append(k)
            if v > v_goal:
                Z = size_scale * cam.f * C.BALL_DIAMETER / np.nanmedian(diam[run])
                tol = depth_tol + 0.02 * rim.depth
                info = {"n_run": len(run), "start_frame": int(ks), "depth_dev_m": float(Z - rim.depth),
                        "depth_tol_m": float(tol)}
                if abs(Z - rim.depth) < tol:        # (d)
                    return True, {**info, "reason": "passed down through the hoop"}
                best = {**info, "reason": "passed the hoop's image but at the wrong depth"}
                skip_until = run[-1]
                break
    return False, best


def label_outcome(cam: Camera, entry_post: Entry | None, t_cross: float | None, times: np.ndarray,
                  cands: list, start_uv: np.ndarray | None, start_diam: float,
                  geometry_reliable: bool = True, size_scale: float = 1.0) -> OutcomeLabel:
    """Combine geometry and image passage (see module docstring).

    ``geometry_reliable=False`` (the shot travels nearly along the line of sight,
    ``shots.view_angle``) lets the image passage decide when it is available."""
    geo, conf, gd = geometry_evidence(entry_post)
    if not geometry_reliable and geo is not None and entry_post is not None and entry_post.reaches_rim:
        gd = {**gd, "note": "line-of-sight shot: geometry downgraded", "geo_call": geo}
        geo = None
    rim = RimImage.from_camera(cam)
    img_made, idetails = None, {}
    if t_cross is not None and np.isfinite(t_cross) and start_uv is not None:
        k0 = int(np.clip(np.searchsorted(times, t_cross - 0.12), 0, len(times) - 1))
        uv, dd = associate_after(cands, times, k0, start_uv, start_diam)
        img_made, idetails = passage_evidence(uv, dd, rim, cam, k0, size_scale)
        idetails["size_scale"] = float(size_scale)
    details = {"geometry": gd, "image": idetails}
    if geo is not None:
        if img_made is None or (img_made == (geo == "made")):
            return OutcomeLabel(geo, min(1.0, conf + (0.1 if img_made is not None else 0.0)), "geometry", details)
        # geometry and image disagree: trust geometry when the ball is far from the rim,
        # the image when it is a clean-entry call (a clean entry that never shows up below
        # the net is suspicious, e.g. a bad calibration).
        if geo == "missed" and gd.get("reason") != "clear of the rim":
            return OutcomeLabel(geo, 0.6, "geometry (image disagrees)", details)
        return OutcomeLabel(geo, 0.55, "geometry (image disagrees)", details)
    if img_made is None:
        if gd.get("geo_call"):
            return OutcomeLabel(gd["geo_call"], 0.4, "geometry (line of sight, low confidence)", details)
        return OutcomeLabel("unknown", 0.0, "none", details)
    return OutcomeLabel("made" if img_made else "missed", 0.7, "image passage", details)
