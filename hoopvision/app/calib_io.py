r"""Session calibration: compute once per tripod session, or load from JSON.

A practice session is filmed from a fixed tripod, so ONE camera
(K, R, t) is valid for every shot.  Calibrating once from the temporal-median
background of the whole session is better than per-shot calibration in
two ways: the median over many minutes removes the shooter and ball more
reliably, and every shot is measured with the same camera.  Calibration
errors then bias all shots the same way, but they do not add scatter between
shots, which is what consistency metrics need.

Calibration JSON schema (version 1)
-----------------------------------
Shared with ``hoopvision/calib_tools.py`` (manual-click calibration and focal
length from metadata).  All lengths are in metres and the world frame is the one in
``hoopvision.constants``: origin on the floor under the rim centre, +z up,
+y from the backboard toward the court.

.. code-block:: json

    {
      "schema": "hoopvision.calibration/1",       // optional, recommended
      "K": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],   // REQUIRED, pixels
      "R": [[...], [...], [...]],                   // REQUIRED, world->camera rotation
      "t": [tx, ty, tz],                            // REQUIRED, world->camera translation [m]
      "width": 1920, "height": 1080,                // REQUIRED, image size [px]
      "dist": [k1, k2],                             // optional radial distortion (default 0)
      "reproj_rmse": 0.8,                           // optional, px
      "source": "manual-clicks" | "auto-backboard" | "synthetic-truth" | ...,
      "focal_prior": [f_mu, f_sigma]                // optional, px (provenance only)
    }

A camera point is X_c = R X_w + t and pixels are x ~ K X_c, so the optical
centre is C = -R^T t.  A JSON calibration is trusted as given.  It is NOT
re-estimated, but the same physical sanity test as the automatic path
(``CalibrationResult.plausible``) is reported.

Focal-length prior
------------------
With a phone's 35 mm-equivalent focal length f35 (EXIF/QuickTime metadata),
the focal length in pixels for a landscape video is f_px = f35 / 36 mm * width.
We pass it to the core calibration as a Gaussian prior (f_px, 3 % * f_px).
This is the single most effective fix for a distant, small backboard
(README, finding 3).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..geometry.calibration import CalibrationResult
from ..geometry.camera import Camera
from ..pipeline import calibrate_video

SCHEMA = "hoopvision.calibration/1"
FOCAL_PRIOR_REL_SIGMA = 0.03


@dataclass
class SessionCalibration:
    """A calibration plus where it came from (stored with the session)."""
    result: CalibrationResult
    source: str

    @property
    def camera(self) -> Camera:
        return self.result.camera


def camera_to_dict(cam: Camera, source: str = "auto-backboard", reproj_rmse: float | None = None,
                   focal_prior: tuple[float, float] | None = None) -> dict:
    """Serialise a Camera to the version-1 JSON schema."""
    d = {"schema": SCHEMA, "K": cam.K.tolist(), "R": cam.R.tolist(), "t": np.asarray(cam.t).tolist(),
         "width": int(cam.width), "height": int(cam.height), "dist": np.asarray(cam.dist).tolist(),
         "source": source}
    if reproj_rmse is not None and np.isfinite(reproj_rmse):
        d["reproj_rmse"] = float(reproj_rmse)
    if focal_prior is not None:
        d["focal_prior"] = [float(focal_prior[0]), float(focal_prior[1])]
    return d


def camera_from_dict(d: dict) -> Camera:
    """Parse the JSON schema. Raises ValueError with a clear message on bad input."""
    missing = [k for k in ("K", "R", "t", "width", "height") if k not in d]
    if missing:
        raise ValueError(f"calibration JSON is missing required keys: {missing}")
    K = np.asarray(d["K"], float)
    R = np.asarray(d["R"], float)
    t = np.asarray(d["t"], float).reshape(3)
    if K.shape != (3, 3) or R.shape != (3, 3):
        raise ValueError("K and R must be 3x3")
    if not np.allclose(R @ R.T, np.eye(3), atol=1e-4) or np.linalg.det(R) < 0:
        raise ValueError("R is not a rotation matrix")
    dist = np.asarray(d.get("dist", [0.0, 0.0]), float).reshape(-1)[:2]
    return Camera(K, R, t, int(d["width"]), int(d["height"]), np.pad(dist, (0, 2 - len(dist))))


def result_from_camera(cam: Camera, reproj_rmse: float = 0.0) -> CalibrationResult:
    """Wrap a known camera in the core CalibrationResult (no covariance information)."""
    return CalibrationResult(cam, float(reproj_rmse), None, np.full((7, 7), np.nan),
                             np.ones(8, bool), cam.f)


def load_calibration(path: str | Path) -> SessionCalibration:
    d = json.loads(Path(path).read_text())
    cam = camera_from_dict(d)
    return SessionCalibration(result_from_camera(cam, d.get("reproj_rmse", 0.0)),
                              f"json:{d.get('source', 'unknown')}")


def save_calibration(path: str | Path, calib: SessionCalibration,
                     focal_prior: tuple[float, float] | None = None) -> None:
    Path(path).write_text(json.dumps(camera_to_dict(calib.camera, calib.source, calib.result.reproj_rmse,
                                                    focal_prior), indent=1))


def focal_prior_tuple(focal_px: float | None) -> tuple[float, float] | None:
    """The CLI's single float -> the core's (mean, sigma) Gaussian prior."""
    if focal_px is None:
        return None
    return float(focal_px), FOCAL_PRIOR_REL_SIGMA * float(focal_px)


def check_image_size(cam: Camera, width: int, height: int) -> Camera:
    """Make a loaded calibration match the video's resolution.

    A calibration made at another resolution with the same aspect ratio is
    rescaled (K scales linearly with the image size).  A different aspect ratio
    means a different crop, so it is rejected.
    """
    if (cam.width, cam.height) == (width, height):
        return cam
    s = width / cam.width
    if abs(height / cam.height - s) > 1e-3:
        raise ValueError(f"calibration is for {cam.width}x{cam.height}, video is {width}x{height}")
    K = cam.K.copy()
    K[:2] *= s
    return Camera(K, cam.R.copy(), cam.t.copy(), width, height, cam.dist.copy())


def calibrate_session(background: np.ndarray, focal_px: float | None = None,
                      calib_json: str | Path | None = None) -> SessionCalibration:
    """Session calibration, from JSON if given, else from the median background.

    ``calibrate_video`` takes the temporal median of the frames it is given.  The
    median of a single (already-median) frame is that frame, so we pass
    ``[background]`` and skip recomputing it.
    Raises ``pipeline.CalibrationError`` if the automatic calibration is implausible.
    """
    H, W = background.shape[:2]
    if calib_json is not None:
        sc = load_calibration(calib_json)
        sc.result.camera = check_image_size(sc.camera, W, H)
        return sc
    cal, _ = calibrate_video([background], focal_prior=focal_prior_tuple(focal_px))
    return SessionCalibration(cal, "auto-backboard" + ("+focal-prior" if focal_px else ""))
