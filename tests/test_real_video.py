"""Fast checks of the real-video helpers (no video files needed)."""
import numpy as np
import cv2

from hoopvision.geometry.camera import Camera
from hoopvision.geometry.lie import exp_so3
from hoopvision.realvideo.calib import WHITE_FRACS, fit_layout_calibration, layout_world
from hoopvision.realvideo.corners import refine_quad
from hoopvision.realvideo.shot import suppress_static
from hoopvision.vision.ball_detector import Detection
from hoopvision import constants as C


def test_refine_quad_recovers_rectangle_edges():
    true = np.array([[60.3, 50.7], [240.6, 40.2], [245.1, 150.4], [58.8, 160.9]])
    m = np.zeros((1600, 2400), np.uint8)   # 8x supersampled rendering, pixel centres at integers
    cv2.fillPoly(m, [np.round((true + 0.5) * 8 - 0.5).astype(np.int32)], 255)
    img = cv2.resize(m.astype(np.float32), (300, 200), interpolation=cv2.INTER_AREA)
    q, rms, _ = refine_quad(img, true + np.array([[1.5, -1.0], [-1.2, 1.4], [1.0, 1.0], [-1.3, -1.2]]), "edge", band=4)
    assert np.max(np.linalg.norm(q - true, axis=1)) < 0.25


def test_suppress_static_keeps_moving_ball():
    def det(u, v):
        return Detection(np.zeros(4), np.array([u, v], float), 10.0, 0.0, 0.0, 1.0)
    cands = [[det(400, 300), det(50 + 10 * k, 200 - 5 * k)] for k in range(10)]
    out = suppress_static(cands)
    assert all(len(c) == 1 and c[0].center[0] != 400 for c in out)


def test_layout_calibration_recovers_scale_from_rim():
    K = Camera.intrinsics(700.0, 480, 270)
    R = exp_so3(np.array([1.45, -0.55, 0.45]))
    Cw = np.array([-6.0, 5.0, 1.3])
    cam = Camera(K, R, -R @ Cw, 960, 540)
    # make the camera look at the rim
    z = C.RIM_CENTER - Cw
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])
    cam = Camera(K, R, -R @ Cw, 960, 540)
    fr = np.vstack([WHITE_FRACS, [[0.35, 0.43], [0.67, 0.43], [0.67, 0.79], [0.35, 0.79]]])
    lay = (1.70, 1.10, 3.90)
    img = cam.project(layout_world(*lay, fr))
    rim = cam.project(C.rim_points_world(24) * [1 + C.RIM_TUBE_RADIUS / C.RIM_RADIUS] * 2 + [0, 0, 0]) \
        if False else cam.project(np.column_stack([C.RIM_EDGE_RADIUS * np.cos(np.linspace(0, 6.2, 24)),
                                                   C.RIM_EDGE_RADIUS * np.sin(np.linspace(0, 6.2, 24)),
                                                   np.full(24, C.RIM_HEIGHT)]))
    cam0 = Camera(Camera.intrinsics(650.0, 480, 270), exp_so3(np.array([0.02, 0.01, 0.0])) @ R,
                  -R @ (Cw + [0.4, -0.3, 0.1]), 960, 540)
    L = fit_layout_calibration(img, fr, (960, 540), cam0, rim, None, (1.5, 1.0, 3.8))
    assert abs(L.layout["W"] - 1.70) < 0.02 and abs(L.layout["Hh"] - 1.10) < 0.02
    assert np.linalg.norm(L.camera.center - Cw) < 0.05
