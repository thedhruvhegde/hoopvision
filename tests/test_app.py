"""Fast tests of the personal training tool (hoopvision.app); tiny synthetic data only."""
from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from hoopvision import constants as C
from hoopvision.app import calib_io, coaching, outcome, report, segment, shots, store, video, zones
from hoopvision.app.detect import detect_candidates_fast
from hoopvision.data.synthetic import ShooterProfile, sample_camera, sample_shot
from hoopvision.physics.rim import Entry
from hoopvision.pipeline import detect_candidates


@pytest.fixture(scope="module")
def scene():
    rng = np.random.default_rng(1)
    gt = sample_shot(rng, ShooterProfile(), shooter_pos=np.array([2.0, 4.0, 0.0]))
    cam = sample_camera(rng, 640, 360, shooter_pos=gt.shooter_pos)
    return cam, gt


# ------------------------------------------------------------------ calibration I/O
def test_calibration_json_roundtrip_and_rescale(tmp_path, scene):
    cam, _ = scene
    p = tmp_path / "cam.json"
    p.write_text(json.dumps(calib_io.camera_to_dict(cam, "test", 0.7)))
    sc = calib_io.load_calibration(p)
    assert np.allclose(sc.camera.P, cam.P) and sc.source == "json:test"
    big = calib_io.check_image_size(sc.camera, 1280, 720)  # same aspect ratio: K scales by 2
    X = np.array([[0.5, 1.0, 2.0], [0, 0, C.RIM_HEIGHT]])
    assert np.allclose(big.project(X), 2 * cam.project(X))
    with pytest.raises(ValueError):
        calib_io.check_image_size(sc.camera, 640, 480)
    bad = calib_io.camera_to_dict(cam)
    bad["R"] = (2 * np.eye(3)).tolist()
    with pytest.raises(ValueError):
        calib_io.camera_from_dict(bad)
    with pytest.raises(ValueError):
        calib_io.camera_from_dict({"K": bad["K"]})
    assert calib_io.focal_prior_tuple(1000.0) == (1000.0, 30.0)


# ------------------------------------------------------------------ detection
def test_fast_detector_matches_core(scene):
    from hoopvision.data.render import Renderer
    cam, gt = scene
    r = Renderer(cam, rng=np.random.default_rng(0))
    k = gt.release_index + 8
    frame = r.frame(np.repeat(gt.ball[k:k + 1], 5, 0), gt.skeleton[k])
    bg = r.frame(None, None)
    a = detect_candidates([frame], bg)[0]
    b = detect_candidates_fast([frame], bg)[0]
    assert len(a) == len(b) >= 1
    for da, db in zip(a, b):
        assert np.allclose(da.center, db.center) and da.diameter == db.diameter


# ------------------------------------------------------------------ segmentation
def _obs_from_path(cam, P, rng, noise_px=0.3):
    uv, Z = cam.project(P, return_depth=True)
    d = cam.f * C.BALL_DIAMETER / Z * (1 + rng.normal(0, 0.02, len(Z)))
    uv = uv + rng.normal(0, noise_px, uv.shape)
    return [segment.FrameObs(uv[k:k + 1], d[k:k + 1], np.ones(1), segment.size_depth_points(cam, uv[k:k + 1], d[k:k + 1]))
            for k in range(len(P))]


def test_segmentation_finds_shots_not_dribbles(scene):
    cam, gt = scene
    rng = np.random.default_rng(3)
    fps = 60.0
    idle = np.tile(gt.ball[0], (90, 1))                                   # ball held at the chest
    t = np.arange(60) / fps
    dribble = np.column_stack([np.full(60, 2.0), np.full(60, 4.0), 0.6 + 0.5 * np.abs(np.sin(6 * t))])
    toss = np.column_stack([np.full(60, -3.0), np.full(60, 3.0),      # high toss far from the rim
                            2.0 + 6 * t - 0.5 * C.G * t ** 2])
    path = np.vstack([idle, gt.ball, idle, dribble, toss, idle, gt.ball, idle])
    obs = _obs_from_path(cam, path, rng)
    wins, diag = segment.segment_observations(obs, fps, cam)
    assert len(wins) == 2
    starts = [90 + gt.release_index, 90 + len(gt.ball) + 90 + 60 + 60 + 90 + gt.release_index]
    for w, s in zip(wins, starts):
        assert w.start <= s < w.first_air < w.stop
        assert 0 <= w.first_air - s < 0.25 * fps
    assert any(d.get("reason") == "does not approach the rim" for d in diag)


def test_group_runs_bridges_small_gaps():
    f = np.zeros(30, bool)
    f[[2, 3, 5, 6, 20, 21]] = True
    assert segment.group_runs(f, 1) == [(2, 6), (20, 21)]
    assert segment.group_runs(np.zeros(5, bool), 2) == []


# ------------------------------------------------------------------ release & propagation
def test_propagate_drag_is_reversible():
    th = np.array([1.0, 5.0, 2.3, -0.5, -4.5, 6.0])
    X1, V1 = shots.propagate_drag(th, 0.0, [0.4])
    X0, V0 = shots.propagate_drag(np.r_[X1[0], V1[0]], 0.4, [0.0])
    assert np.allclose(X0[0], th[:3], atol=1e-6) and np.allclose(V0[0], th[3:], atol=1e-6)


def test_release_from_residual_growth(scene):
    cam, gt = scene
    fps = 60.0
    times = gt.times - gt.times[0]
    t_rel_true = -gt.times[0]                       # release is at gt time 0
    uv = cam.project(gt.ball) + np.random.default_rng(0).normal(0, 0.3, (len(times), 2))
    diam = cam.f * C.BALL_DIAMETER / cam.to_camera(gt.ball)[:, 2]
    theta = np.r_[gt.release_point, gt.release_velocity]
    t_air = times[gt.release_index + 6]
    t_rel = shots.estimate_release(cam, uv, diam, times, theta, t_rel_true, t_air)
    assert abs(t_rel - t_rel_true) < 1.5 / fps


def test_view_angle(scene):
    cam, _ = scene
    d = C.RIM_CENTER[:2] - cam.center[:2]
    along = C.RIM_CENTER[:2] - 5 * d / np.linalg.norm(d)
    perp = 5 * np.array([-d[1], d[0]]) / np.linalg.norm(d)
    assert shots.view_angle(cam, along) < 1 and abs(shots.view_angle(cam, perp) - 90) < 1


# ------------------------------------------------------------------ outcome
def _entry(rho):
    return Entry(True, 1.0, np.array([0.0, rho, C.RIM_HEIGHT]), np.array([0, -4.0, -4.0]), 45.0, 5.7, rho,
                 depth_err=-rho, lateral_err=0.0)


def test_geometry_evidence():
    assert outcome.geometry_evidence(_entry(0.02))[0] == "made"
    assert outcome.geometry_evidence(_entry(0.5))[0] == "missed"
    assert outcome.geometry_evidence(_entry(0.2))[0] is None          # rim contact: undecided
    flat = _entry(0.03)
    flat.angle_deg = 38.0                         # effective hoop depth half-width only ~3.5 cm
    assert outcome.geometry_evidence(flat)[0] is None
    assert outcome.geometry_evidence(Entry(False))[0] == "missed"


def _image_path(cam, P):
    uv, Z = cam.project(P, return_depth=True)
    return uv, cam.f * C.BALL_DIAMETER / Z


def test_passage_evidence_made_vs_bounce_vs_wrong_depth(scene):
    cam, _ = scene
    rim = outcome.RimImage.from_camera(cam)
    z = np.linspace(C.RIM_HEIGHT + 0.4, C.RIM_HEIGHT - 0.8, 25)
    through = np.column_stack([np.zeros(25), np.zeros(25), z])
    ok, info = outcome.passage_evidence(*_image_path(cam, through), rim, cam, 0)
    assert ok, info
    # rim-out: arrives at the rim, bounces up and away horizontally
    s = np.linspace(0, 1, 25)
    bounce = np.column_stack([1.2 * s, 0.6 * s, C.RIM_HEIGHT + 0.1 + 0.6 * s - 1.2 * s ** 2])
    assert not outcome.passage_evidence(*_image_path(cam, bounce), rim, cam, 0)[0]
    # straight down but 2 m in front of the rim along the line of sight (same image path region)
    toward = (cam.center - C.RIM_CENTER) * [1, 1, 0]
    toward /= np.linalg.norm(toward)
    uv, d = _image_path(cam, through)
    uv_f, d_f = _image_path(cam, through + 2.0 * toward)
    ok_f, info_f = outcome.passage_evidence(uv, d_f, rim, cam, 0)
    assert not ok_f and "depth" in info_f["reason"]


def test_associate_after_follows_nearest(scene):
    from hoopvision.vision.ball_detector import Detection
    T = 10
    cands = [[Detection(np.zeros(4), np.array([100.0 + 5 * k, 50.0 + 3 * k]), 10.0, 0, 0, 1.0),
              Detection(np.zeros(4), np.array([400.0, 300.0]), 10.0, 0, 0, 0.9)] for k in range(T)]
    cands[4] = []                                    # one dropped frame
    uv, d = outcome.associate_after(cands, np.arange(T) / 60, 0, np.array([100.0, 50.0]), 10.0)
    assert np.isnan(uv[4, 0]) and np.allclose(uv[9], [145, 77])


# ------------------------------------------------------------------ store
def _rec(i, made, depth, lat, dist=4.0):
    r = shots.ShotRecord(i, 100 * i, 100 * i + 90, ok=True, release_x=0.5, release_y=dist, release_height=2.3,
                         release_speed=7.0 + 0.4 * dist + 0.05 * i, release_angle=50 + 0.3 * i,
                         shot_distance=dist + 0.1 * i, zone=zones.court_zone(0.5, dist), apex=4.2,
                         entry_angle=41.0, depth_err=depth, lateral_err=lat, reaches_rim=True,
                         p_make=0.4, outcome="made" if made else "missed", release_time=10.0 * i)
    r.details = {"outcome": {"x": np.float64(1.5)}}
    return r


def test_store_roundtrip_and_replace(tmp_path):
    con = store.connect(tmp_path / "s.db")
    sess = {"player": "ann", "recorded_at": "2026-11-01T10:00:00", "analyzed_at": "x", "video_path": "/v.mp4"}
    recs = [_rec(0, True, 0.02, 0.01), _rec(1, False, -0.2, np.nan)]
    sid = store.save_session(con, sess, recs)
    back = store.load_shots(con, sid)
    assert len(back) == 2 and back[1].outcome == "missed" and np.isnan(back[1].lateral_err)
    assert back[0].reaches_rim is True and back[0].details["outcome"]["x"] == 1.5
    sid2 = store.save_session(con, sess, recs[:1])   # re-analysis replaces the session
    assert len(store.load_sessions(con, "ann")) == 1 and len(store.load_shots(con, sid2)) == 1
    assert con.execute("SELECT COUNT(*) FROM shots").fetchone()[0] == 1
    assert store.players(con) == ["ann"]


# ------------------------------------------------------------------ coaching & report
def test_depth_tolerance_matches_effective_hoop():
    assert abs(coaching.depth_tolerance(45) - (C.RIM_RADIUS - C.BALL_RADIUS / np.sin(np.pi / 4))) < 1e-12
    assert coaching.depth_tolerance(40) < coaching.depth_tolerance(45) < coaching.depth_tolerance(50)
    assert coaching.depth_tolerance(30) < 0


def test_cues_short_and_flat():
    rng = np.random.default_rng(0)
    recs = [_rec(i, i % 3 == 0, -0.12 + 0.2 * rng.normal(), 0.03 * rng.normal(), dist=3 + 0.5 * i) for i in range(8)]
    st = coaching.session_stats(recs)
    assert st.n_labelled == 8 and np.isfinite(st.sens_speed_cm_per_pct) and st.sens_speed_cm_per_pct > 1
    titles = [c.title for c in coaching.coaching_cues(st)]
    assert "Distance control is your main error" in titles and "Flat arc" in titles
    assert coaching.coaching_cues(coaching.session_stats(recs[:2]))[0].title == "Not enough shots yet"


def test_reports_are_self_contained(tmp_path):
    recs = [_rec(i, i % 2 == 0, 0.1 * np.sin(i), 0.05 * np.cos(i), dist=2 + 0.6 * i) for i in range(6)]
    recs.append(shots.ShotRecord(6, 700, 790, ok=False, error="too few tracked flight frames"))
    sess = {"player": "ann <b>", "recorded_at": "2026-11-01T10:00:00", "video_path": "v.mp4", "calib_source": "x"}
    h = report.session_html(sess, recs)
    assert h.count("<svg") == 3 and "<title>Shot 1 (made)" in h and "ann &lt;b&gt;" in h
    assert "<script" not in h and "src=" not in h and "@import" not in h and "url(http" not in h
    sess2 = dict(sess, recorded_at="2026-11-08T10:00:00")
    t = report.trend_html("ann", [sess, sess2], [recs, recs[:4]])
    assert t.count("<svg") == 1 and "2026-11-08" in t


def test_zones():
    assert zones.court_zone(0, 1) == "paint"
    assert zones.court_zone(3, 3) == "mid left wing"       # +x is the shooter's left
    assert zones.court_zone(-6.7, 0.5) == "three right corner"
    assert zones.court_zone(0, 7) == "three center"
    assert zones.court_zone(np.nan, 1) == ""


# ------------------------------------------------------------------ video
def test_video_window_and_background(tmp_path):
    p = str(tmp_path / "v.avi")
    vw = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    for k in range(40):
        f = np.full((48, 64, 3), 100, np.uint8)
        f[:, :8] = 5 * k                      # frame id in a stripe
        if k % 10 < 3:
            f[20:30, 30:40] = 250             # transient object: removed by the median
        vw.write(f)
    vw.release()
    info = video.probe(p)
    assert info.n_frames == 40 and info.width == 64
    seq = [f for _, f in video.iter_frames(p)]
    win = video.read_window(p, 12, 17)
    assert len(win) == 5 and all(np.array_equal(a, b) for a, b in zip(win, seq[12:17]))
    bg = video.subsampled_background(p, info.n_frames, n_samples=13)
    assert abs(int(bg[25, 35, 0]) - 100) < 10


def test_cli_parser():
    from hoopvision.app.cli import build_parser
    a = build_parser().parse_args(["analyze", "v.mp4", "--db", "x.db", "--player", "me", "--focal-prior", "900"])
    assert a.focal_prior == 900.0 and a.calib is None
    a = build_parser().parse_args(["report", "--db", "x.db", "--player", "me", "--out", "t.html"])
    assert a.out == "t.html"
