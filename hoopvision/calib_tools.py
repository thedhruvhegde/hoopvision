r"""Practical calibration tools for real phone videos.

    python -m hoopvision.calib_tools VIDEO --out calib.json [--manual corners.json] [--qa qa.png]

Contents
--------
* focal_prior_from_metadata(video)   -- (f_mu, f_sigma) in pixels from QuickTime/MP4 tags (ffprobe)
* focal_px_from_35mm(f35, W, H)      -- the 35 mm-equivalent -> pixels conversion (diagonal convention)
* manual calibration from clicked board / shooter's-square corners (JSON, CLI, or matplotlib ginput)
* save_calibration / load_calibration -- the JSON exchange format consumed by other apps
* draw_calibration_qa                 -- overlay of court lines, backboard, rim and a 1 m floor grid

35 mm-equivalent focal length
-----------------------------
A "35 mm-equivalent" focal length f35 is the focal length that would give the
same angle of view on a full-frame 36 x 24 mm sensor.  The standard (CIPA
DC-008 / EXIF FocalLengthIn35mmFilm) matches the angle of view along the
**diagonal**, whose length on full frame is  d35 = sqrt(36^2 + 24^2) = 43.27 mm.
For a pinhole camera the half diagonal field of view satisfies
        tan(theta_d / 2) = (d_px / 2) / f_px = (43.27 / 2) / f35 ,
hence
        f_px = f35 * d_px / 43.27 ,     d_px = sqrt(W^2 + H^2) .
The often-quoted  f_px = f35 / 36 * W  matches the *width* instead; the two agree
only for a 3:2 image (where W/d = 36/43.27).  For 16:9 video  d_px = 1.147 W, so
the width formula overestimates f by  43.27 / (36 * 1.147) - 1 = +4.8 %, i.e. it
is biased by about the whole accuracy budget of the calibration.  The diagonal
formula is also orientation-invariant (portrait or landscape give the same f).

Caveat (why the prior is soft): phones often record video on a CROP of the
sensor (16:9 window of a 4:3 sensor, plus electronic stabilisation margins), and
it is not standardised whether a video's 35 mm tag describes the recorded frame
or the lens in photo mode.  `reference="4:3"` interprets the tag as describing
the full-width 4:3 sensor frame (diagonal 5/4 W), which gives a 9 % larger f
than the frame-diagonal reading for 16:9 video.  We therefore return a prior with
a default sigma of 6 % and let the image (backboard + rim) decide within it.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys

import cv2
import numpy as np

from . import constants as C
from .geometry.calibration import CalibrationResult, calibrate_from_backboard
from .geometry.camera import Camera
from .geometry.conics import distance_to_projected_circle, project_circle

FULL_FRAME_DIAGONAL_MM = float(np.hypot(36.0, 24.0))   # 43.267 mm

# ======================================================================= focal prior
_F35_KEYS = (
    "com.apple.quicktime.camera.focal_length.35mm_equivalent",   # iPhone (mdta)
    "focallengthin35mmformat", "focal_length_35mm", "focallength35mm",   # EXIF-style exporters
)
_LENS_KEYS = ("com.apple.quicktime.camera.lens_model", "com.apple.quicktime.model",
              "com.android.model", "model", "com.android.manufacturer", "make")


def focal_px_from_35mm(f35_mm: float, width: int, height: int, reference: str = "frame") -> float:
    r"""35 mm-equivalent focal length -> focal length in pixels (diagonal convention).

        f_px = f35 * d_px / 43.27 mm

    reference = "frame": d_px is the diagonal of the W x H frame itself;
    reference = "4:3"  : the tag refers to the full-width 4:3 sensor frame of
                         which the video is a centre crop, d_px = max(W, H) * 5/4.
    """
    if f35_mm <= 0 or width <= 0 or height <= 0:
        raise ValueError("focal length and image size must be positive")
    if reference == "frame":
        d_px = float(np.hypot(width, height))
    elif reference == "4:3":
        d_px = 1.25 * max(width, height)
    else:
        raise ValueError(f"unknown reference {reference!r}")
    return float(f35_mm * d_px / FULL_FRAME_DIAGONAL_MM)


def ffprobe_metadata(video: str, ffprobe: str | None = None) -> dict:
    """Raw ffprobe JSON (format + streams, including QuickTime 'mdta' tags)."""
    exe = ffprobe or shutil.which("ffprobe") or "/usr/bin/ffprobe"
    out = subprocess.run([exe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", video],
                         capture_output=True, text=True, timeout=60)
    if out.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {out.stderr.strip()}")
    return json.loads(out.stdout)


def _all_tags(meta: dict) -> dict:
    tags = {}
    for k, v in (meta.get("format", {}).get("tags") or {}).items():
        tags[k.lower()] = v
    for st in meta.get("streams", []):
        for k, v in (st.get("tags") or {}).items():
            tags.setdefault(k.lower(), v)
    return tags


def _video_size(meta: dict) -> tuple[int, int] | None:
    for st in meta.get("streams", []):
        if st.get("codec_type") == "video" and st.get("width"):
            return int(st["width"]), int(st["height"])
    return None


def parse_focal_metadata(meta: dict) -> dict:
    """Extract {'f35': float|None, 'lens': str|None, 'size': (W, H)|None} from ffprobe JSON."""
    tags = _all_tags(meta)
    f35 = None
    for k in _F35_KEYS:
        if k in tags:
            m = re.search(r"[-+]?\d*\.?\d+", str(tags[k]))
            if m and float(m.group()) > 0:
                f35 = float(m.group())
                break
    if f35 is None:  # any other tag mentioning a 35 mm equivalent
        for k, v in tags.items():
            if "35mm" in k.replace("_", "").replace(".", ""):
                m = re.search(r"[-+]?\d*\.?\d+", str(v))
                if m and float(m.group()) > 0:
                    f35 = float(m.group())
                    break
    lens = next((str(tags[k]) for k in _LENS_KEYS if k in tags), None)
    return {"f35": f35, "lens": lens, "size": _video_size(meta)}


def focal_prior_from_metadata(video: str, width: int | None = None, height: int | None = None,
                              sigma_frac: float = 0.06, reference: str = "frame",
                              meta: dict | None = None) -> tuple[float, float] | None:
    """(f_mu, f_sigma) in pixels from the video's 35 mm-equivalent tag, or None.

    width/height: the size of the frames you will actually calibrate on
    (defaults to the stream size; pass them if you resize frames -- f scales
    with the image).  sigma_frac: relative std of the prior (see module doc).
    """
    try:
        meta = ffprobe_metadata(video) if meta is None else meta
    except (OSError, RuntimeError, subprocess.TimeoutExpired, json.JSONDecodeError):
        return None
    info = parse_focal_metadata(meta)
    if info["f35"] is None:
        return None
    if width is None or height is None:
        if info["size"] is None:
            return None
        width, height = info["size"]
    f = focal_px_from_35mm(info["f35"], width, height, reference)
    return f, sigma_frac * f


# ======================================================================= manual corners
def board_plane_corners(kind: str) -> np.ndarray:
    r"""Plane coordinates (x, z) of 4 corners in IMAGE-VISUAL order TL, TR, BR, BL.

    Seen from the court, world +x is image-LEFT (x = y cross z with y toward the
    court), so the visual top-left corner is (+x, top), etc.
      board_outer   : physical board edge, 72 x 42 in (1.829 x 1.067 m)
      white_field   : corners of the white field inside the 2-in painted frame
                      (= the detector's keypoints 0-3)
      square_center : centre-line of the 2-in shooter's-square stripe, 24 x 18 in
                      (= the detector's keypoints 4-7; bottom line level with the rim)
      square_outer  : outside corners of the painted square (centre + 1 in)
      square_inner  : inside corners of the painted square (centre - 1 in)
    """
    hb = C.BORDER_WIDTH / 2
    if kind == "board_outer":
        hw, z0, z1 = C.BACKBOARD_WIDTH / 2, C.BACKBOARD_BOTTOM, C.BACKBOARD_BOTTOM + C.BACKBOARD_HEIGHT
    elif kind == "white_field":
        w = C.backboard_white_corners_plane()
        hw, z0, z1 = w[1, 0], w[2, 1], w[0, 1]
    elif kind in ("square_center", "square_outer", "square_inner"):
        d = {"square_center": 0.0, "square_outer": hb, "square_inner": -hb}[kind]
        hw = C.INNER_BOX_WIDTH / 2 + d
        z0, z1 = C.INNER_BOX_BOTTOM - d, C.INNER_BOX_BOTTOM + C.INNER_BOX_HEIGHT + d
    else:
        raise ValueError(f"unknown corner set {kind!r}")
    return np.array([[hw, z1], [-hw, z1], [-hw, z0], [hw, z0]], float)


CORNER_SETS = ("board_outer", "white_field", "square_center", "square_outer", "square_inner")


def load_manual_corners(path: str) -> dict:
    """Read a corners JSON file.

    Format (any subset of the corner sets; each is 4 [u, v] pixel points in
    visual order top-left, top-right, bottom-right, bottom-left as seen in the
    image; null for a corner you cannot see):
        {"image_size": [1920, 1080],                     # optional: size the clicks refer to
         "board_outer":  [[u, v], [u, v], [u, v], [u, v]],
         "square_outer": [[u, v], [u, v], [u, v], null]}
    """
    with open(path) as fh:
        d = json.load(fh)
    return d


def manual_correspondences(corners: dict, image_size: tuple[int, int] | None = None):
    """(plane_pts (N,2), img_pts (N,2)) from a corners dict; rescales clicks made
    on an image of a different size (corners['image_size']) to `image_size`."""
    plane, img = [], []
    s = np.ones(2)
    if image_size is not None and corners.get("image_size"):
        s = np.asarray(image_size, float) / np.asarray(corners["image_size"], float)
    for k in CORNER_SETS:
        pts = corners.get(k)
        if pts is None:
            continue
        if len(pts) != 4:
            raise ValueError(f"{k}: need 4 corners (TL, TR, BR, BL), got {len(pts)}")
        P = board_plane_corners(k)
        for i, p in enumerate(pts):
            if p is None:
                continue
            plane.append(P[i])
            img.append(np.asarray(p, float) * s)
    if len(plane) < 4:
        raise ValueError("manual calibration needs at least 4 corners")
    return np.array(plane), np.array(img)


def parse_corner_arg(s: str) -> list[list[float]]:
    """'u1,v1,u2,v2,u3,v3,u4,v4' -> [[u1, v1], ...] (TL, TR, BR, BL)."""
    v = [float(x) for x in s.replace(";", ",").split(",") if x.strip()]
    if len(v) != 8:
        raise ValueError("expected 8 comma-separated numbers: u1,v1,...,u4,v4 (TL, TR, BR, BL)")
    return [v[i:i + 2] for i in range(0, 8, 2)]


def click_corners(frame: np.ndarray, sets=("board_outer", "square_outer")) -> dict | None:
    """Interactive helper: click TL, TR, BR, BL for each corner set (matplotlib ginput).
    Returns None when no interactive display is available (headless servers)."""
    import matplotlib
    backend = matplotlib.get_backend().lower()
    headless = (sys.platform.startswith("linux") and not os.environ.get("DISPLAY")
                and not os.environ.get("WAYLAND_DISPLAY"))
    if headless or backend in ("agg", "pdf", "svg", "ps", "cairo", "template") or "inline" in backend:
        return None
    import matplotlib.pyplot as plt
    out = {"image_size": [int(frame.shape[1]), int(frame.shape[0])]}
    for k in sets:
        fig = plt.figure(figsize=(12, 7))
        plt.imshow(frame[..., ::-1])
        plt.title(f"{k}: click TL, TR, BR, BL (as seen in the image); right-click / Enter to skip")
        pts = plt.ginput(4, timeout=0)
        plt.close(fig)
        if len(pts) == 4:
            out[k] = [[float(u), float(v)] for u, v in pts]
    return out


def _rim_refine(cal: CalibrationResult, bg: np.ndarray, img_pts, plane_pts, focal_prior, ransac_threshold,
                rim_band_px: float = 2.0) -> CalibrationResult:
    """Add rim edge pixels near the predicted rim (same acceptance test as
    pipeline.calibrate_video): keep the rim-refined camera only if it does not
    degrade the keypoint fit and moves f by < 3 sigma of the keypoint-only estimate."""
    from .vision.backboard import rim_edge_points
    cam = cal.camera
    Cimg = project_circle(cam.K, cam.R, cam.t, C.RIM_CENTER, C.RIM_EDGE_RADIUS)
    pts = rim_edge_points(bg, Cimg, band=6.0)
    if len(pts):
        pts = pts[distance_to_projected_circle(cam, C.RIM_CENTER, C.RIM_EDGE_RADIUS, pts) < rim_band_px]
    if len(pts) <= 30:
        return cal
    W, H = bg.shape[1], bg.shape[0]
    cal_r = calibrate_from_backboard(img_pts, (W, H), plane_pts=plane_pts, rim_edge_pts=pts,
                                     focal_prior=focal_prior, ransac_threshold=ransac_threshold)
    sd_f = np.sqrt(cal.covariance[6, 6]) if np.isfinite(cal.covariance[6, 6]) else 0.02 * cam.f
    if (cal_r.plausible and cal_r.reproj_rmse < 1.5 * cal.reproj_rmse + 0.5
            and abs(cal_r.camera.f - cam.f) < 3 * max(sd_f, 0.005 * cam.f)):
        return cal_r
    return cal


def calibrate_manual(corners: dict, image_size: tuple[int, int], focal_prior=None,
                     background: np.ndarray | None = None, ransac_threshold: float = 8.0) -> CalibrationResult:
    """Calibration from user-supplied corners (any of CORNER_SETS).

    With exactly 4 corners the homography is exactly determined, so the focal
    length comes only from the image of the absolute conic (and the prior):
    give both the board and the shooter's-square corners (8 points) and/or a
    metadata focal prior whenever possible.  If `background` is given, rim edge
    pixels are added (non-coplanar, constrains f).  Clicks are noisier than the
    detector, hence the generous RANSAC threshold.
    """
    plane, img = manual_correspondences(corners, image_size)
    cal = calibrate_from_backboard(img, image_size, plane_pts=plane, focal_prior=focal_prior,
                                   ransac_threshold=ransac_threshold)
    if background is not None and cal.plausible:
        cal = _rim_refine(cal, background, img, plane, focal_prior, ransac_threshold)
    return cal


# ======================================================================= JSON I/O
def calibration_to_dict(cam: Camera, reproj_rmse: float, source: str = "auto",
                        focal_prior: tuple[float, float] | None = None) -> dict:
    """The exchange schema:
    {"K": 3x3, "R": 3x3, "t": [3], "width": int, "height": int,
     "reproj_rmse": float, "source": "auto"|"manual", "focal_prior": [mu, sigma] | null}
    Conventions: x ~ K (R X + t), X in the hoopvision world frame (metres; origin on
    the floor below the rim centre, z up, y from the backboard toward the court)."""
    if source not in ("auto", "manual"):
        raise ValueError("source must be 'auto' or 'manual'")
    return {"K": np.asarray(cam.K, float).tolist(), "R": np.asarray(cam.R, float).tolist(),
            "t": np.asarray(cam.t, float).ravel().tolist(), "width": int(cam.width), "height": int(cam.height),
            "reproj_rmse": float(reproj_rmse), "source": source,
            "focal_prior": None if focal_prior is None else [float(focal_prior[0]), float(focal_prior[1])]}


def save_calibration(path: str, cal: CalibrationResult | Camera, source: str = "auto",
                     focal_prior: tuple[float, float] | None = None, reproj_rmse: float | None = None) -> dict:
    cam = cal.camera if isinstance(cal, CalibrationResult) else cal
    rmse = cal.reproj_rmse if isinstance(cal, CalibrationResult) else (np.nan if reproj_rmse is None else reproj_rmse)
    d = calibration_to_dict(cam, rmse if reproj_rmse is None else reproj_rmse, source, focal_prior)
    with open(path, "w") as fh:
        json.dump(d, fh, indent=2)
    return d


def load_calibration(path: str) -> tuple[Camera, dict]:
    """-> (Camera, the raw dict).  Validates the schema and that R is a rotation."""
    with open(path) as fh:
        d = json.load(fh)
    for k in ("K", "R", "t", "width", "height", "reproj_rmse", "source", "focal_prior"):
        if k not in d:
            raise ValueError(f"calibration JSON lacks {k!r}")
    K, R, t = np.array(d["K"], float), np.array(d["R"], float), np.array(d["t"], float)
    if K.shape != (3, 3) or R.shape != (3, 3) or t.shape != (3,):
        raise ValueError("bad K/R/t shapes")
    if not np.allclose(R @ R.T, np.eye(3), atol=1e-6) or np.linalg.det(R) < 0:
        raise ValueError("R is not a rotation matrix")
    return Camera(K, R, t, int(d["width"]), int(d["height"])), d


# ======================================================================= QA overlay
COURTS = {
    # baseline y, lane half-width, free-throw-line y, 3-pt radius  (metres, world frame: rim centre at y = 0)
    "nba": dict(baseline=C.BACKBOARD_Y - 1.219, lane=2.438, ft=C.BACKBOARD_Y + 4.572, three=7.24),
    "fiba": dict(baseline=-1.575, lane=2.45, ft=5.8 - 1.575, three=6.75),
    "ncaa": dict(baseline=C.BACKBOARD_Y - 1.219, lane=1.829, ft=C.BACKBOARD_Y + 4.572, three=6.75),
    "hs": dict(baseline=C.BACKBOARD_Y - 1.219, lane=1.829, ft=C.BACKBOARD_Y + 4.572, three=6.02),
    "render": dict(baseline=-1.2, lane=2.44, ft=4.6, three=7.24),   # the synthetic renderer's court
}


def _draw_polyline_3d(img, cam: Camera, X: np.ndarray, color, thick=1, n_sub=8):
    """Project a 3-D polyline, subdividing it and dropping parts behind the camera
    (z_c < 0.1 m) so that lines crossing the image plane are drawn correctly."""
    X = np.asarray(X, float)
    dense = [X[0]]
    for a, b in zip(X[:-1], X[1:]):
        for s in np.linspace(0, 1, n_sub + 1)[1:]:
            dense.append(a + s * (b - a))
    D = np.array(dense)
    Z = cam.to_camera(D)[:, 2]
    uv = cam.project(D)
    seg = []
    for k in range(len(D)):
        ok = Z[k] > 0.1 and np.all(np.abs(uv[k]) < 1e5)
        if ok:
            seg.append(uv[k])
        if (not ok or k == len(D) - 1) and len(seg) >= 2:
            cv2.polylines(img, [np.round(np.array(seg) * 16).astype(np.int32)], False, color, thick,
                          cv2.LINE_AA, shift=4)
        if not ok:
            seg = []


def draw_calibration_qa(frame: np.ndarray, cam: Camera, court: str = "nba", grid_step: float = 1.0,
                        keypoints: np.ndarray | None = None) -> np.ndarray:
    """Overlay the calibrated model on a frame for eyeballing.

    green  : 1 m floor grid (z = 0) -- straight, evenly foreshortened lines if K, R, t are right
    yellow : court lines of the chosen rule set (baseline, lane, free-throw line, 3-pt arc)
    cyan   : backboard outline, white-field and shooter's-square centre-line
    orange : rim (inner circle, z = 10 ft)
    magenta: the detected / clicked keypoints (if given) and their model projections (white)
    Misalignment of the board/rim says the calibration is wrong; misalignment of
    the floor lines alone usually means a different court standard or lens distortion.
    """
    img = frame.copy()
    g = COURTS[court]
    y0, y1 = g["baseline"], 11.0
    for x in np.arange(-8.0, 8.0 + 1e-9, grid_step):
        _draw_polyline_3d(img, cam, np.array([[x, y0, 0], [x, y1, 0]]), (60, 160, 60), 1, 24)
    for y in np.arange(np.ceil(y0), y1 + 1e-9, grid_step):
        _draw_polyline_3d(img, cam, np.array([[-8, y, 0], [8, y, 0]]), (60, 160, 60), 1, 24)
    yel = (0, 220, 255)
    _draw_polyline_3d(img, cam, np.array([[-7.5, y0, 0], [7.5, y0, 0]]), yel, 2, 24)
    L, ft = g["lane"], g["ft"]
    _draw_polyline_3d(img, cam, np.array([[-L, y0, 0], [-L, ft, 0], [L, ft, 0], [L, y0, 0]]), yel, 2, 16)
    a = np.linspace(0, 2 * np.pi, 64)
    _draw_polyline_3d(img, cam, np.column_stack([1.8 * np.cos(a), ft + 1.8 * np.sin(a), 0 * a]), yel, 1, 2)
    a = np.linspace(-np.pi / 2, np.pi / 2, 90)
    arc = np.column_stack([g["three"] * np.sin(a), g["three"] * np.cos(a), 0 * a])
    arc = arc[arc[:, 1] >= y0]
    if len(arc) > 1:
        _draw_polyline_3d(img, cam, arc, yel, 2, 2)
    cyan = (255, 255, 0)
    yb = C.BACKBOARD_Y

    def rect3(P):
        Q = np.column_stack([P[:, 0], np.full(4, yb), P[:, 1]])
        return np.vstack([Q, Q[:1]])
    for k in ("board_outer", "white_field", "square_center"):
        _draw_polyline_3d(img, cam, rect3(board_plane_corners(k)), cyan, 1, 4)
    _draw_polyline_3d(img, cam, C.rim_points_world(96)[list(range(96)) + [0]], (0, 128, 255), 1, 1)
    # stanchion-free reference: vertical through the rim centre to the floor
    _draw_polyline_3d(img, cam, np.array([[0, 0, 0], [0, 0, C.RIM_HEIGHT]]), (200, 200, 200), 1, 8)
    if keypoints is not None:
        proj = cam.project(C.backboard_keypoints_world())
        for p, q in zip(np.asarray(keypoints, float), proj):
            if np.all(np.isfinite(p)):
                cv2.circle(img, tuple(np.round(p).astype(int)), 4, (255, 0, 255), 1, cv2.LINE_AA)
            cv2.circle(img, tuple(np.round(q).astype(int)), 1, (255, 255, 255), -1, cv2.LINE_AA)
    txt = f"f = {cam.f:.0f} px   centre = ({cam.center[0]:.2f}, {cam.center[1]:.2f}, {cam.center[2]:.2f}) m"
    cv2.putText(img, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    return img


# ======================================================================= video I/O + CLI
def read_frames(video: str, max_frames: int = 45, max_seconds: float | None = 20.0) -> tuple[list[np.ndarray], float]:
    """Evenly spaced frames from the first `max_seconds` of the video (enough for
    a temporal-median background; bounded memory at 1080p/4K)."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if max_seconds is not None and n > 0:
        n = min(n, int(max_seconds * fps))
    frames = []
    if n > 0:
        want = set(np.unique(np.linspace(0, n - 1, min(max_frames, n)).round().astype(int)).tolist())
        for k in range(n):
            ok = cap.grab()
            if not ok:
                break
            if k in want:
                ok, f = cap.retrieve()
                if ok:
                    frames.append(f)
    else:  # unknown length: take the first max_frames
        while len(frames) < max_frames:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
    cap.release()
    if not frames:
        raise RuntimeError(f"no frames decoded from {video}")
    return frames, float(fps)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hoopvision.calib_tools",
                                 description="Calibrate a fixed phone camera from a basketball video.")
    ap.add_argument("video")
    ap.add_argument("--out", required=True, help="calibration JSON to write")
    ap.add_argument("--manual", help="corners JSON (see load_manual_corners); skips the automatic detector")
    ap.add_argument("--board-corners", help="outer board corners u1,v1,...,u4,v4 (TL, TR, BR, BL)")
    ap.add_argument("--square-corners", help="OUTER shooter's-square corners u1,v1,...,u4,v4 (TL, TR, BR, BL)")
    ap.add_argument("--click", action="store_true", help="click the corners in a window (needs a display)")
    ap.add_argument("--qa", help="write a QA overlay PNG")
    ap.add_argument("--court", default="nba", choices=sorted(COURTS))
    ap.add_argument("--focal-sigma", type=float, default=0.06, help="relative sigma of the metadata focal prior")
    ap.add_argument("--focal-reference", default="frame", choices=["frame", "4:3"])
    ap.add_argument("--focal-35mm", type=float, help="override: 35 mm-equivalent focal length [mm]")
    ap.add_argument("--no-metadata", action="store_true", help="do not use a metadata focal prior")
    ap.add_argument("--max-frames", type=int, default=45)
    a = ap.parse_args(argv)

    frames, _ = read_frames(a.video, a.max_frames)
    H, W = frames[0].shape[:2]
    prior = None
    if a.focal_35mm:
        f = focal_px_from_35mm(a.focal_35mm, W, H, a.focal_reference)
        prior = (f, a.focal_sigma * f)
    elif not a.no_metadata:
        prior = focal_prior_from_metadata(a.video, W, H, a.focal_sigma, a.focal_reference)
    print(f"{len(frames)} frames {W}x{H}; focal prior: "
          + (f"{prior[0]:.1f} +- {prior[1]:.1f} px" if prior else "none"))

    from .vision.backboard import median_background
    corners = None
    if a.manual:
        corners = load_manual_corners(a.manual)
    if a.board_corners or a.square_corners:
        corners = dict(corners or {})
        if a.board_corners:
            corners["board_outer"] = parse_corner_arg(a.board_corners)
        if a.square_corners:
            corners["square_outer"] = parse_corner_arg(a.square_corners)
    bg = median_background(frames)
    if a.click and corners is None:
        corners = click_corners(bg)
        if corners is None:
            print("no interactive display: --click ignored", file=sys.stderr)
    kp = None
    if corners is not None:
        cal = calibrate_manual(corners, (W, H), focal_prior=prior, background=bg)
        source = "manual"
    else:
        from .pipeline import CalibrationError, calibrate_video
        try:
            cal, bg = calibrate_video(frames, focal_prior=prior)
        except (CalibrationError, RuntimeError, np.linalg.LinAlgError, ValueError) as ex:
            print(f"automatic calibration failed: {ex}\n"
                  "  -> supply corners with --manual corners.json, --board-corners/--square-corners or --click",
                  file=sys.stderr)
            return 2
        source = "auto"
        try:
            from .vision.backboard import detect_backboard
            kp = detect_backboard(bg)
        except RuntimeError:
            kp = None
    if not cal.plausible:
        print("warning: calibration is physically implausible (check the QA image)", file=sys.stderr)
    save_calibration(a.out, cal, source, prior)
    c = cal.camera
    print(f"{source}: f = {c.f:.1f} px, camera centre = {np.round(c.center, 3)} m, "
          f"reprojection RMSE = {cal.reproj_rmse:.2f} px -> {a.out}")
    if a.qa:
        cv2.imwrite(a.qa, draw_calibration_qa(bg, c, a.court, keypoints=kp))
        print(f"QA overlay -> {a.qa}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
