import numpy as np
import pytest

from hoopvision import constants as C
from hoopvision.geometry.calibration import (calibrate_from_backboard, decompose_projection, dlt_projection_matrix,
                                             flipped_planar_pose, focal_from_homography, pnp_known_K)
from hoopvision.geometry.camera import Camera, pose_jacobian
from hoopvision.geometry.conics import (distance_to_projected_circle, ellipse_geometry, fit_ellipse_direct,
                                        project_circle, sampson_distance)
from hoopvision.geometry.homography import dlt_homography, ransac_homography, transfer_error
from hoopvision.geometry.lie import exp_so3, hat, left_jacobian_so3, log_so3, look_at, project_to_so3
from hoopvision.geometry.triangulation import triangulate_dlt, triangulate_midpoint, triangulate_refine
from hoopvision.optim.lm import levenberg_marquardt, numerical_jacobian


@pytest.fixture
def cam():
    R, t = look_at([3.0, 7.0, 1.6], [0, 0, 3.2])
    return Camera(Camera.intrinsics(1400, 960, 540), R, t)


def test_so3_roundtrip_and_hat():
    rng = np.random.default_rng(0)
    for _ in range(50):
        w = rng.normal(size=3)
        w *= rng.uniform(0, np.pi - 1e-3) / np.linalg.norm(w)
        R = exp_so3(w)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(R), 1)
        assert np.allclose(log_so3(R), w, atol=1e-8)
        v = rng.normal(size=3)
        assert np.allclose(hat(w) @ v, np.cross(w, v))


def test_left_jacobian():
    rng = np.random.default_rng(1)
    w, dw = rng.normal(size=3), 1e-6 * rng.normal(size=3)
    lhs = exp_so3(w + dw)
    rhs = exp_so3(left_jacobian_so3(w) @ dw) @ exp_so3(w)
    assert np.allclose(lhs, rhs, atol=1e-11)


def test_procrustes():
    R = exp_so3([0.3, -0.2, 1.0])
    assert np.allclose(project_to_so3(R + 1e-3 * np.random.default_rng(0).normal(size=(3, 3))), R, atol=5e-3)


def test_pose_jacobian_matches_numeric(cam):
    X = np.array([[0.5, -0.2, 3.1], [-1, 1, 2.0]])
    _, J = pose_jacobian(cam, X, with_focal=True)
    x0 = np.r_[log_so3(cam.R), cam.t, cam.f]

    def f(x):
        c = Camera(Camera.intrinsics(x[6], 960, 540), exp_so3(x[:3]), x[3:6])
        return c.project(X).ravel()

    def retract(x, d):
        return np.r_[log_so3(exp_so3(d[:3]) @ exp_so3(x[:3])), x[3:6] + d[3:6], x[6] + d[6]]

    Jn = numerical_jacobian(f, x0, retract=retract)
    assert np.allclose(J.reshape(-1, 7), Jn, rtol=1e-5, atol=1e-4)


def test_rays_and_backprojection(cam):
    X = np.array([[0.3, 0.2, 3.0]])
    uv, Z = cam.project(X, return_depth=True)
    assert np.allclose(cam.backproject_depth(uv, Z), X)
    d = cam.rays(uv)[0]
    v = X[0] - cam.center
    assert np.allclose(d, v / np.linalg.norm(v))


def test_homography_dlt_exact_and_ransac():
    rng = np.random.default_rng(2)
    H = np.array([[1.2, 0.1, 30], [-0.05, 0.9, 10], [1e-4, 2e-4, 1]])
    src = rng.uniform(0, 500, (40, 2))
    dst = (np.c_[src, np.ones(40)] @ H.T)
    dst = dst[:, :2] / dst[:, 2:]
    He = dlt_homography(src, dst)
    assert np.allclose(He / He[2, 2], H, atol=1e-8)
    noisy = dst + rng.normal(0, 0.5, dst.shape)
    noisy[:8] += rng.uniform(30, 80, (8, 2))
    Hr, res = ransac_homography(src, noisy, threshold=2.0)
    assert res.inliers[8:].mean() > 0.95 and res.inliers[:8].sum() == 0
    assert np.median(transfer_error(Hr, src[8:], dst[8:], symmetric=False)) < 0.5


def test_focal_from_homography(cam):
    p = C.backboard_points_plane()
    H = dlt_homography(p, cam.project(C.backboard_points_world()))
    assert abs(focal_from_homography(H, 960, 540) - 1400) < 1e-3


def test_calibration_recovers_camera(cam):
    rng = np.random.default_rng(3)
    kp = cam.project(C.backboard_keypoints_world()) + rng.normal(0, 0.2, (8, 2))
    P = C.rim_points_world(80)
    P[:, :2] *= C.RIM_EDGE_RADIUS / C.RIM_RADIUS
    rim = cam.project(P) + rng.normal(0, 0.2, (80, 2))
    r = calibrate_from_backboard(kp, (1920, 1080), rim_edge_pts=rim, focal_prior=(1400 * 1.01, 42))
    assert abs(r.camera.f / 1400 - 1) < 0.02
    assert np.linalg.norm(r.camera.center - cam.center) < 0.15
    assert r.reproj_rmse < 0.5


def test_flipped_pose_is_a_different_valid_pose(cam):
    c = np.array([0.0, C.BACKBOARD_Y, 3.4])
    R2, t2 = flipped_planar_pose(cam.R, cam.t, np.array([0.0, 1, 0]), c)
    assert np.allclose(R2 @ R2.T, np.eye(3), atol=1e-10)
    assert np.allclose(R2 @ c + t2, cam.R @ c + cam.t)      # centre fixed
    assert not np.allclose(R2, cam.R)


def test_dlt_projection_and_rq(cam):
    rng = np.random.default_rng(4)
    X = rng.uniform(-2, 2, (12, 3)) + [0, 0, 3]
    K, R, t = decompose_projection(dlt_projection_matrix(X, cam.project(X)))
    assert np.allclose(K, cam.K, atol=1e-6) and np.allclose(R, cam.R, atol=1e-9) and np.allclose(t, cam.t, atol=1e-8)
    c2 = pnp_known_K(X, cam.project(X), cam.K)
    assert np.allclose(c2.R, cam.R, atol=1e-8)


def test_ellipse_fit_and_circle_projection(cam):
    Cimg = project_circle(cam.K, cam.R, cam.t, C.RIM_CENTER, C.RIM_RADIUS)
    pts = cam.project(C.rim_points_world(50))
    assert np.abs(sampson_distance(Cimg, pts)).max() < 1e-6
    Cf = fit_ellipse_direct(pts)
    g1, g2 = ellipse_geometry(Cimg), ellipse_geometry(Cf)
    assert np.allclose(g1["center"], g2["center"], atol=1e-6)
    assert np.allclose(g1["axes"], g2["axes"], atol=1e-6)
    assert distance_to_projected_circle(cam, C.RIM_CENTER, C.RIM_RADIUS, pts, n=720).max() < 0.05


def test_triangulation(cam):
    R2, t2 = look_at([-4.0, 5.0, 1.5], [0, 0, 3.0])
    cam2 = Camera(cam.K.copy(), R2, t2)
    X = np.array([0.4, 0.7, 3.4])
    u1, u2 = cam.project(X[None])[0], cam2.project(X[None])[0]
    assert np.allclose(triangulate_dlt([cam, cam2], [u1, u2]), X, atol=1e-8)
    assert np.allclose(triangulate_midpoint(cam, u1, cam2, u2), X, atol=1e-8)
    Xr, cov, rms = triangulate_refine([cam, cam2], [u1 + 0.3, u2 - 0.2])
    assert np.linalg.norm(Xr - X) < 0.02 and np.all(np.linalg.eigvalsh(cov) > 0)


def test_lm_rosenbrock():
    f = lambda x: np.array([10 * (x[1] - x[0] ** 2), 1 - x[0]])  # noqa: E731
    r = levenberg_marquardt(f, np.array([-1.2, 1.0]))
    assert np.allclose(r.x, [1, 1], atol=1e-6)
