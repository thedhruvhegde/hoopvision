"""Tests for hoopvision.calib_tools and the v2 backboard detector."""
import json
import shutil
import subprocess

import cv2
import numpy as np
import pytest

from hoopvision import calib_tools as CT
from hoopvision import constants as C
from hoopvision.data.render import Renderer
from hoopvision.data.synthetic import ShooterProfile, sample_camera, sample_shot


# ------------------------------------------------------------------ focal prior
def test_focal_35mm_diagonal_convention():
    # 3:2 frame: the diagonal convention coincides with the width convention f35/36*W
    assert CT.focal_px_from_35mm(28.0, 3000, 2000) == pytest.approx(28.0 / 36.0 * 3000, rel=1e-3)
    # 16:9: f = f35 * hypot(W, H) / 43.27; the width formula would be ~4.8 % too large
    f = CT.focal_px_from_35mm(26.0, 1920, 1080)
    assert f == pytest.approx(26.0 * np.hypot(1920, 1080) / np.hypot(36, 24), rel=1e-9)
    assert f == pytest.approx(1323.7, abs=0.5)
    assert (26.0 / 36 * 1920) / f - 1 == pytest.approx(0.048, abs=0.002)
    # orientation invariance (portrait video) and the 4:3-sensor reading
    assert CT.focal_px_from_35mm(26.0, 1080, 1920) == pytest.approx(f)
    assert CT.focal_px_from_35mm(26.0, 1920, 1080, "4:3") == pytest.approx(26.0 * 2400 / np.hypot(36, 24))
    # the half-diagonal FOV of the equivalent full-frame lens is reproduced
    assert np.arctan(np.hypot(1920, 1080) / 2 / f) == pytest.approx(np.arctan(np.hypot(36, 24) / 2 / 26.0))


def test_parse_metadata_and_prior():
    meta = {"format": {"tags": {"com.apple.quicktime.camera.focal_length.35mm_equivalent": "26",
                                "com.apple.quicktime.camera.lens_model": "iPhone 13 back camera 5.1mm f/1.6"}},
            "streams": [{"codec_type": "video", "width": 1920, "height": 1080, "tags": {}}]}
    info = CT.parse_focal_metadata(meta)
    assert info["f35"] == 26.0 and info["size"] == (1920, 1080) and "iPhone" in info["lens"]
    mu, sd = CT.focal_prior_from_metadata("unused.mov", meta=meta)
    assert mu == pytest.approx(1323.7, abs=0.5) and sd == pytest.approx(0.06 * mu)
    # frames resized to 1280x720 -> f scales with the image
    mu2, _ = CT.focal_prior_from_metadata("unused.mov", 1280, 720, meta=meta)
    assert mu2 == pytest.approx(mu * 2 / 3)
    assert CT.focal_prior_from_metadata("x", meta={"format": {}, "streams": []}) is None


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg")
def test_ffprobe_reads_quicktime_tag(tmp_path):
    raw = tmp_path / "raw.mp4"
    w = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 180))
    for _ in range(3):
        w.write(np.full((180, 320, 3), 128, np.uint8))
    w.release()
    out = tmp_path / "tagged.mov"
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(raw), "-c", "copy", "-movflags", "use_metadata_tags",
                        "-metadata", "com.apple.quicktime.camera.focal_length.35mm_equivalent=26", str(out)])
    if r.returncode != 0:
        pytest.skip("ffmpeg could not write the tag")
    mu, _ = CT.focal_prior_from_metadata(str(out))
    assert mu == pytest.approx(26 * np.hypot(320, 180) / np.hypot(36, 24), rel=1e-6)


# ------------------------------------------------------------------ manual corners
def _camera(seed=3):
    rng = np.random.default_rng(seed)
    gt = sample_shot(rng, ShooterProfile())
    return sample_camera(rng, shooter_pos=gt.shooter_pos), gt, rng


def _project_plane(cam, P):
    return cam.project(np.column_stack([P[:, 0], np.full(len(P), C.BACKBOARD_Y), P[:, 1]]))


def test_corner_sets_geometry():
    wf = CT.board_plane_corners("white_field")
    kp = C.backboard_keypoints_plane()
    # visual TL, TR, BR, BL = (+x, top), (-x, top), (-x, bot), (+x, bot) = keypoints [1, 0, 3, 2]
    assert np.allclose(wf, kp[[1, 0, 3, 2]])
    assert np.allclose(CT.board_plane_corners("square_center"), kp[[5, 4, 7, 6]])
    bo = CT.board_plane_corners("board_outer")
    assert np.isclose(bo[0, 0] - bo[1, 0], C.BACKBOARD_WIDTH) and np.isclose(bo[0, 1] - bo[3, 1], C.BACKBOARD_HEIGHT)
    so, si = CT.board_plane_corners("square_outer"), CT.board_plane_corners("square_inner")
    assert np.isclose((so[0, 0] - so[1, 0]) - (si[0, 0] - si[1, 0]), 2 * C.BORDER_WIDTH)
    assert CT.parse_corner_arg("1,2,3,4,5,6,7,8") == [[1, 2], [3, 4], [5, 6], [7, 8]]


def test_manual_calibration_recovers_camera(tmp_path):
    cam, _, _ = _camera()
    rng = np.random.default_rng(1)
    corners = {"image_size": [cam.width, cam.height]}
    for k in ("board_outer", "square_outer"):
        corners[k] = (_project_plane(cam, CT.board_plane_corners(k)) + rng.normal(0, 0.5, (4, 2))).tolist()
    corners["square_outer"][3] = None          # one corner hidden behind the rim
    p = tmp_path / "corners.json"
    p.write_text(json.dumps(corners))
    cal = CT.calibrate_manual(CT.load_manual_corners(str(p)), (cam.width, cam.height),
                              focal_prior=(cam.f * 1.02, 0.06 * cam.f))
    assert cal.plausible
    assert abs(cal.camera.f / cam.f - 1) < 0.05
    assert np.linalg.norm(cal.camera.center - cam.center) < 0.5
    # clicks made on a half-resolution preview are rescaled
    half = {"image_size": [cam.width // 2, cam.height // 2],
            "board_outer": (np.asarray(corners["board_outer"]) / 2).tolist()}
    pl, im = CT.manual_correspondences(half, (cam.width, cam.height))
    assert np.allclose(im, corners["board_outer"])


def test_save_load_schema(tmp_path):
    cam, _, _ = _camera()
    p = tmp_path / "calib.json"
    d = CT.save_calibration(str(p), cam, "manual", (1000.0, 60.0), reproj_rmse=0.7)
    raw = json.loads(p.read_text())
    assert set(raw) == {"K", "R", "t", "width", "height", "reproj_rmse", "source", "focal_prior"}
    assert raw == d and raw["source"] == "manual" and raw["focal_prior"] == [1000.0, 60.0]
    assert isinstance(raw["width"], int) and len(raw["t"]) == 3 and np.array(raw["K"]).shape == (3, 3)
    cam2, _ = CT.load_calibration(str(p))
    X = np.random.default_rng(0).uniform(-3, 3, (10, 3)) + [0, 3, 1.5]
    assert np.allclose(cam2.project(X), cam.project(X))
    CT.save_calibration(str(p), cam, "auto", None, reproj_rmse=0.3)
    assert json.loads(p.read_text())["focal_prior"] is None
    with pytest.raises(ValueError):
        CT.calibration_to_dict(cam, 0.1, source="guess")


def test_qa_overlay_draws_model():
    cam, gt, rng = _camera()
    img = Renderer(cam, rng).frame(None, None)
    qa = CT.draw_calibration_qa(img, cam, court="render", keypoints=cam.project(C.backboard_keypoints_world()))
    assert qa.shape == img.shape
    changed = np.any(qa != img, axis=2)
    assert changed.mean() > 0.01
    # the rim and board outline are drawn where the camera projects them
    for X in (C.rim_points_world(8), C.backboard_points_world()[:4]):
        for u, v in np.round(cam.project(X)).astype(int):
            assert changed[max(v - 2, 0):v + 3, max(u - 2, 0):u + 3].any()


# ------------------------------------------------------------------ detector + CLI
@pytest.mark.parametrize("seed", [102, 129])   # oblique boards on which the v1 detector failed by > 50 px
def test_backboard_detector_oblique(seed):
    from hoopvision.vision.backboard import detect_backboard
    rng = np.random.default_rng(seed)
    gt = sample_shot(rng, ShooterProfile())
    cam = sample_camera(rng, shooter_pos=gt.shooter_pos)
    img = Renderer(cam, rng).frame(None, gt.skeleton[0])
    err = np.linalg.norm(detect_backboard(img) - cam.project(C.backboard_keypoints_world()), axis=1)
    assert err.max() < 2.0


def test_cli_auto_end_to_end(tmp_path):
    cam, gt, rng = _camera(seed=11)
    r = Renderer(cam, rng)
    vid = tmp_path / "shot.avi"
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 30, (cam.width, cam.height))
    for k in range(0, 12):
        w.write(r.frame(None, gt.skeleton[min(5 * k, len(gt.skeleton) - 1)]))
    w.release()
    out, qa = tmp_path / "calib.json", tmp_path / "qa.png"
    assert CT.main([str(vid), "--out", str(out), "--qa", str(qa), "--court", "render", "--max-frames", "12"]) == 0
    c, d = CT.load_calibration(str(out))
    assert d["source"] == "auto" and d["focal_prior"] is None
    assert abs(c.f / cam.f - 1) < 0.05 and np.linalg.norm(c.center - cam.center) < 0.5
    assert cv2.imread(str(qa)) is not None
