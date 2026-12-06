import numpy as np

from hoopvision import constants as C
from hoopvision.geometry.camera import Camera
from hoopvision.geometry.lie import look_at
from hoopvision.optim.lm import numerical_jacobian
from hoopvision.physics.ballistic import fit_ballistic, fit_free_acceleration
from hoopvision.physics.drag_fit import entry_drag, fit_drag, integrate_sensitivity, make_probability_drag
from hoopvision.physics.dynamics import aim_with_drag, drag_free_launch, integrate, simulate_shot
from hoopvision.physics.rim import (disc_probability_gaussian, entry_from_theta, entry_jacobian, rule_disc,
                                    rule_effective_hoop)


def _cam():
    R, t = look_at([5.0, 6.0, 1.5], [0.5, 2.5, 3.0])
    return Camera(Camera.intrinsics(1500, 960, 540), R, t)


def test_drag_free_launch_hits_target_at_angle():
    x0 = np.array([0.5, 5.0, 2.2])
    v = drag_free_launch(x0, C.RIM_CENTER, 45)
    e = entry_from_theta(np.r_[x0, v])
    assert e.offset < 1e-9 and abs(e.angle_deg - 45) < 1e-9


def test_aim_with_drag_and_made_shot():
    x0 = np.array([1.5, 5.5, 2.3])
    v = aim_with_drag(x0, C.RIM_CENTER, 45)
    out = simulate_shot(x0, v)
    assert out.made and out.swish


def test_parabola_fit_recovers_drag_free_trajectory():
    rng = np.random.default_rng(0)
    cam = _cam()
    x0 = np.array([1.0, 5.0, 2.3])
    v0 = drag_free_launch(x0, C.RIM_CENTER, 47)
    t = np.arange(0, 0.9, 1 / 60)
    X = x0 + np.outer(t, v0) + 0.5 * np.outer(t ** 2, C.GRAVITY)
    uv, Z = cam.project(X, return_depth=True)
    d = cam.f * C.BALL_DIAMETER / Z
    uv_n = uv + rng.normal(0, 0.5, uv.shape)
    uv_n[7] += 50  # outlier
    fit = fit_ballistic(cam, uv_n, t, d + rng.normal(0, 0.5, len(t)), rng=rng)
    assert not fit.inliers[7]
    assert np.linalg.norm(fit.p0 - x0) < 0.05 and np.linalg.norm(fit.v0 - v0) < 0.1
    # free acceleration recovers g as a self-check of metric scale
    _, _, a = fit_free_acceleration(cam, uv, t, d)
    assert np.allclose(a, C.GRAVITY, atol=1e-6)


def test_gravity_alone_fixes_scale():
    """No size cue at all: metric trajectory from rays + known g."""
    cam = _cam()
    x0 = np.array([-1.0, 4.0, 2.3])
    v0 = drag_free_launch(x0, C.RIM_CENTER, 50)
    t = np.arange(0, 0.8, 1 / 60)
    X = x0 + np.outer(t, v0) + 0.5 * np.outer(t ** 2, C.GRAVITY)
    fit = fit_ballistic(cam, cam.project(X), t, None, use_size=False, robust=False)
    assert np.allclose(fit.theta, np.r_[x0, v0], atol=1e-6)


def test_sensitivity_matrix_and_entry_jacobian():
    th = np.r_[1.5, 5.5, 2.3, aim_with_drag(np.array([1.5, 5.5, 2.3]), C.RIM_CENTER, 45)]
    f = lambda q: integrate_sensitivity(q, [0.4, 0.8])[0].ravel()  # noqa: E731
    Ja = integrate_sensitivity(th, [0.4, 0.8])[2][:, :3, :].reshape(-1, 6)
    assert np.abs(numerical_jacobian(f, th) - Ja).max() < 1e-6

    def g(q):
        e, _ = entry_drag(q, with_clearance=False)
        return np.r_[e.point[:2], np.radians(e.angle_deg)]
    assert np.abs(numerical_jacobian(g, th) - entry_drag(th)[1]).max() < 1e-6
    # analytic parabola entry Jacobian
    thp = np.r_[1.0, 5.0, 2.3, drag_free_launch(np.array([1.0, 5.0, 2.3]), C.RIM_CENTER, 45)]

    def h(q):
        e = entry_from_theta(q, with_clearance=False)
        return np.r_[e.point[:2], np.radians(e.angle_deg)]
    assert np.abs(numerical_jacobian(h, thp) - entry_jacobian(thp)).max() < 1e-6


def test_drag_fit_beats_parabola_on_extrapolation():
    rng = np.random.default_rng(1)
    cam = _cam()
    x0 = np.array([1.5, 5.5, 2.3])
    v = aim_with_drag(x0, C.RIM_CENTER, 45)
    t = np.arange(0, 0.75, 1 / 60)
    X, _ = integrate(x0, v, t)
    uv, Z = cam.project(X, return_depth=True)
    d = cam.f * C.BALL_DIAMETER / Z
    uv_n, d_n = uv + rng.normal(0, 1, uv.shape), d + rng.normal(0, 1, len(d))
    par = fit_ballistic(cam, uv_n, t, d_n, rng=rng)
    dr = fit_drag(cam, uv_n, t, d_n, theta0=par.theta)
    e_par = entry_from_theta(par.theta)
    e_drag, _ = entry_drag(dr.theta)
    assert e_drag.offset < 0.05 < e_par.offset
    assert make_probability_drag(dr.theta, dr.cov, n=400) > 0.9


def test_rules_and_disc_probability():
    th = np.r_[0.0, 5.0, 2.3, drag_free_launch(np.array([0.0, 5.0, 2.3]), C.RIM_CENTER, 45)]
    e = entry_from_theta(th)
    assert rule_disc(e) and rule_effective_hoop(e)
    # P(|X|<R) for an isotropic Gaussian at the origin = 1 - exp(-R^2 / 2 s^2)
    s, R = 0.05, 0.1
    p = disc_probability_gaussian(np.zeros(2), s * s * np.eye(2), R)
    assert abs(p - (1 - np.exp(-R * R / (2 * s * s)))) < 1e-4
    assert C.MIN_ENTRY_ANGLE > 30 and C.MIN_ENTRY_ANGLE < 33


def test_backward_integration_and_sensitivity():
    """Regression: negative times used to silently return the state at t_ref."""
    th = np.r_[0.0, 5.0, 2.3, 0.5, -6.0, 6.0]
    X, V, Phi = integrate_sensitivity(th, [-0.3, 0.2, -0.1])
    Xf, _, _ = integrate_sensitivity(np.r_[X[0], V[0]], [0.3])
    assert np.allclose(Xf[0], th[:3], atol=1e-10)
    Jn = numerical_jacobian(lambda q: integrate_sensitivity(q, [-0.25])[0][0], th)
    assert np.abs(integrate_sensitivity(th, [-0.25])[2][0, :3, :] - Jn).max() < 1e-6


def test_net_kills_horizontal_speed():
    x0 = np.array([1.5, 5.5, 2.3])
    out = simulate_shot(x0, aim_with_drag(x0, C.RIM_CENTER, 45))
    after = np.arange(len(out.positions)) > np.flatnonzero(out.positions[:, 2] >= C.RIM_HEIGHT)[-1]
    below = after & (out.positions[:, 2] < C.RIM_HEIGHT - 0.3)
    assert out.made and below.any() and np.all(np.hypot(*out.positions[below, :2].T) < C.RIM_RADIUS)
