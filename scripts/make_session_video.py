#!/usr/bin/env python3
r"""Render a synthetic multi-shot practice session (one tripod camera) with ground truth.

    python scripts/make_session_video.py --shots 10 --seed 3 --out results/app_demo/session.mp4

Timeline of each shot i (60 fps by default):

    walk (1.0 s)  : the shooter walks from spot i-1 to spot i holding the ball at the chest
    stand (0.5-1.5 s, random): standing at spot i, ball held
    shot          : ``sample_shot`` (0.55 s gather + flight + rim/board collisions;
                    made shots get a net-caught fall, see ``net_passage``)
    after (1.2 s) : the ball falls to the floor and bounces (restitution 0.6)

Every shot uses the same camera, chosen so that the backboard, every spot and
every arc are in view.  The ground-truth JSON holds, per shot: the frame window,
release frame and time, release state, true outcome (from the collision
simulator), true rim-plane entry (drag model, ignoring collisions, which is the
quantity the app estimates), and the true camera in the app's calibration
JSON schema (``<out>.camera.json``).  Use that file to test the ``--calib`` path.

Rendering uses at most ``--workers`` processes (default 2).  The MP4 is
written with OpenCV's mp4v codec and, if ffmpeg exists, re-encoded to H.264
(CRF 23) to keep it to a few MB.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hoopvision import constants as C  # noqa: E402
from hoopvision.app.calib_io import camera_to_dict  # noqa: E402
from hoopvision.data.render import Renderer  # noqa: E402
from hoopvision.data.synthetic import ShooterProfile, camera_sees, sample_camera, sample_shot  # noqa: E402
from hoopvision.physics.drag_fit import entry_drag  # noqa: E402


# --------------------------------------------------------------------- scene
def sample_spots(rng: np.random.Generator, n: int, r_range=(2.0, 7.3), max_angle=70.0) -> np.ndarray:
    """Floor positions spread over the half court: shuffled angles, varied distances."""
    ang = np.radians(np.linspace(-max_angle, max_angle, n) + rng.normal(0, 4, n))
    r = rng.uniform(*r_range, n)
    spots = np.column_stack([r * np.sin(ang), r * np.cos(ang), np.zeros(n)])
    return spots[rng.permutation(n)]


def choose_camera(rng, spots: np.ndarray, width: int, height: int, tries: int = 400):
    """A tripod view that contains every spot, the shooter's head and each arc's apex."""
    for _ in range(tries):
        cam = sample_camera(rng, width, height, shooter_pos=spots.mean(0))
        apex = 0.5 * (spots + C.RIM_CENTER) + [0, 0, 1.6]
        pts = np.vstack([spots, spots + [0, 0, 2.6], apex])
        if camera_sees(cam, pts, margin=-25).all():
            return cam
    raise RuntimeError("no camera sees all spots; use fewer/closer spots")


def bounce_path(x0: np.ndarray, v0: np.ndarray, n: int, fps: float, e: float = 0.6) -> np.ndarray:
    """Free fall with floor bounces (vertical restitution e, 15 % horizontal loss per bounce)."""
    x, v = x0.astype(float).copy(), v0.astype(float).copy()
    out = np.empty((n, 3))
    h = 1.0 / fps
    for k in range(n):
        for _ in range(4):  # 4 sub-steps per frame
            v = v + C.GRAVITY * h / 4
            x = x + v * h / 4
            if x[2] < C.BALL_RADIUS and v[2] < 0:
                x[2] = C.BALL_RADIUS
                v[2] = -e * v[2]
                v[:2] *= 0.85
        out[k] = x
    return out


def net_passage(ball: np.ndarray, fps: float) -> np.ndarray:
    """Replace the simulator's post-crossing path of a MADE shot with a net-caught fall.

    The collision simulator keeps 60 % of the velocity, horizontal component
    included, after a made crossing, so the ball drifts up to ~0.7 m sideways
    "through" the net.  A real net funnels the ball down toward the rim axis.
    From the downward crossing of the rim plane we use
        xy(tau) = xy_c exp(-tau / 0.15 s) + 0.15 v_xy tau,
        z(tau)  = z_c + 0.5 v_z tau - g tau^2 / 2.
    """
    z = ball[:, 2]
    i = int(np.argmax(z))
    down = np.flatnonzero((z[i:-1] >= C.RIM_HEIGHT) & (z[i + 1:] < C.RIM_HEIGHT))
    if len(down) == 0:
        return ball
    c = i + down[0] + 1
    Xc, Vc = ball[c], (ball[c] - ball[c - 1]) * fps
    tau = np.arange(len(ball) - c) / fps
    out = ball.copy()
    out[c:, :2] = Xc[:2] * np.exp(-tau / 0.15)[:, None] + 0.15 * np.outer(tau, Vc[:2])
    out[c:, 2] = Xc[2] + 0.5 * Vc[2] * tau - 0.5 * C.G * tau ** 2
    return out


def smoothstep(s):
    s = np.clip(s, 0, 1)
    return s * s * (3 - 2 * s)


def build_session(rng, n_shots: int, fps: float, profile: ShooterProfile, width: int, height: int):
    """Global per-frame ball positions and skeletons, plus per-shot ground truth."""
    spots = sample_spots(rng, n_shots)
    cam = choose_camera(rng, spots, width, height)
    balls, skels, shots = [], [], []
    n = 0
    prev = None  # (spot, last skeleton, last ball)
    for i, s in enumerate(spots):
        gt = sample_shot(rng, profile, shooter_pos=s, fps=fps)
        # --- walk from the previous spot (pose of this shot's first frame, translated)
        n_walk = int(1.0 * fps) if prev is not None else 0
        for k in range(n_walk):
            off = (prev[0] - s) * (1 - smoothstep((k + 1) / n_walk))
            skels.append(gt.skeleton[0] + off)
            balls.append(gt.ball[0] + off)
        n_stand = int(rng.uniform(0.5, 1.5) * fps)
        for _ in range(n_stand):
            skels.append(gt.skeleton[0])
            balls.append(gt.ball[0])
        start = n + n_walk + n_stand
        path = net_passage(gt.ball, fps) if gt.made else gt.ball
        skels.extend(gt.skeleton)
        balls.extend(path)
        v_end = (path[-1] - path[-2]) * fps
        n_after = int(1.2 * fps)
        balls.extend(bounce_path(path[-1], v_end, n_after, fps))
        skels.extend([gt.skeleton[-1]] * n_after)
        ent, _ = entry_drag(np.r_[gt.release_point, gt.release_velocity])
        v = gt.release_velocity
        shots.append({
            "index": i, "shot_start_frame": start, "shot_end_frame": start + len(gt.times),
            "release_frame": start + gt.release_index,
            "release_time_s": (start - gt.times[0] * fps) / fps,  # gt.times has release at t=0
            "made": bool(gt.made), "swish": bool(gt.swish), "rim_hits": int(gt.rim_hits),
            "shooter_pos": gt.shooter_pos.tolist(), "release_point": gt.release_point.tolist(),
            "release_velocity": v.tolist(), "release_speed": float(np.linalg.norm(v)),
            "release_angle": float(np.degrees(np.arctan2(v[2], np.hypot(v[0], v[1])))),
            "release_height": float(gt.release_point[2]), "distance": float(gt.meta["distance"]),
            "entry_angle": ent.angle_deg, "entry_speed": ent.speed, "depth_err": ent.depth_err,
            "lateral_err": ent.lateral_err, "entry_offset": ent.offset, "apex": ent.apex_height,
        })
        n = len(balls)
        prev = (s, gt.skeleton[-1], gt.ball[-1])
    # 1 s of idle at the end so the last bounce is in the video
    skels.extend([skels[-1]] * int(fps))
    balls.extend([balls[-1]] * int(fps))
    return cam, np.array(balls), np.array(skels), shots


# --------------------------------------------------------------------- render
def _render_chunk(args):
    cam, balls, skels, k0, k1, fps, seed = args
    r = Renderer(cam, rng=np.random.default_rng(seed))
    t_all = np.arange(len(balls)) / fps
    frames = []
    for k in range(k0, k1):
        ts = t_all[k] + np.linspace(-r.exposure / 2, r.exposure / 2, r.n_sub)
        P = np.column_stack([np.interp(ts, t_all, balls[:, j]) for j in range(3)])
        frames.append(r.frame(P, skels[k]))
    return frames


def render_video(path: str, cam, balls, skels, fps: float, workers: int, seed: int, chunk: int = 90) -> None:
    tmp = path + ".mp4v.mp4"
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (cam.width, cam.height))
    jobs = [(cam, balls, skels, k, min(k + chunk, len(balls)), fps, seed * 7919 + k)
            for k in range(0, len(balls), chunk)]
    with Pool(workers) as pool:
        for frames in pool.imap(_render_chunk, jobs):
            for f in frames:
                vw.write(f)
    vw.release()
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264", "-crf", "23",
                        "-preset", "medium", "-pix_fmt", "yuv420p", path], check=True)
        os.remove(tmp)
    else:
        os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shots", type=int, default=10)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--skill", type=float, default=1.1,
                    help="multiplies the default shooter's execution noise (more misses)")
    ap.add_argument("--entry-angle", type=float, default=44.0)
    ap.add_argument("--out", default="results/app_demo/session.mp4")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    rng = np.random.default_rng(a.seed)
    prof = ShooterProfile(name="synthetic", entry_angle=a.entry_angle, sigma_speed=0.012 * a.skill,
                          sigma_azimuth_deg=0.9 * a.skill, sigma_elev_deg=0.9 * a.skill)
    cam, balls, skels, shots = build_session(rng, a.shots, a.fps, prof, a.width, a.height)
    t0 = time.time()
    render_video(a.out, cam, balls, skels, a.fps, a.workers, a.seed)
    base = os.path.splitext(a.out)[0]
    with open(base + ".camera.json", "w") as fh:
        json.dump(camera_to_dict(cam, source="synthetic-truth"), fh, indent=1)
    gt = {"video": os.path.basename(a.out), "fps": a.fps, "n_frames": len(balls), "width": a.width,
          "height": a.height, "seed": a.seed, "profile": vars(prof), "camera": camera_to_dict(cam, "synthetic-truth"),
          "shots": shots}
    with open(base + ".gt.json", "w") as fh:
        json.dump(gt, fh, indent=1, default=float)
    made = sum(s["made"] for s in shots)
    print(f"wrote {a.out}: {len(balls)} frames ({len(balls) / a.fps:.1f} s), {len(shots)} shots, "
          f"{made} made, {os.path.getsize(a.out) / 1e6:.1f} MB, render {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
