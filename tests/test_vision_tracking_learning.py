import numpy as np
from scipy import signal, stats

from hoopvision.learning.logistic import LogisticRegression, sigmoid
from hoopvision.learning.metrics import brier, delong_test, murphy_decomposition, roc_auc
from hoopvision.pose.kinematics import joint_angle, savgol_filter
from hoopvision.tracking.kalman import BallKalman, ca_matrices
from hoopvision.vision.ball_detector import blob_moments, shape_from_moments
from hoopvision.vision.boxes import average_precision, iou_matrix, nms
from hoopvision.vision.canny import canny
from hoopvision.vision.filters import gaussian_blur
from hoopvision.vision.hough import fit_line_tls, hough_lines


def test_canny_subpixel_step_edge():
    img = np.zeros((40, 40))
    img[:, 20:] = 100.0
    img = gaussian_blur(img, 1.0)
    out = canny(img, sigma=1.0, return_all=True, subpixel=True)
    xs = out["points"][:, 0]
    assert np.abs(np.median(xs) - 19.5) < 0.15  # edge between pixel 19 and 20


def test_hough_and_tls():
    img = np.zeros((100, 100), bool)
    for x in range(100):
        y = int(round(0.5 * x + 10))
        if y < 100:
            img[y, x] = True
    rho, theta, votes = hough_lines(img, top_k=1)[0]
    assert abs(np.degrees(theta) - (90 + np.degrees(np.arctan(0.5)))) < 1.0
    ys, xs = np.nonzero(img)
    l = fit_line_tls(np.c_[xs, ys].astype(float))
    assert abs(-l[0] / l[1] - 0.5) < 0.02


def test_blur_invariant_diameter():
    yy, xx = np.mgrid[0:80, 0:80]
    r = 10.0
    disc = (xx - 40) ** 2 + (yy - 40) ** 2 <= r * r
    alpha = signal.convolve2d(disc.astype(float), np.ones((1, 15)) / 15, mode="same")  # blurred matte
    _, _, S0 = blob_moments(disc)
    _, _, S1 = blob_moments(alpha > 0, weights=alpha)
    d0, L0, _ = shape_from_moments(S0)
    d1, L1, _ = shape_from_moments(S1)
    assert abs(d0 - 2 * r) < 1.0 and abs(d1 - d0) < 0.1 and abs(L1 - 15) < 1.0


def test_iou_nms_ap():
    A = np.array([[0, 0, 10, 10.0]])
    B = np.array([[5, 0, 15, 10.0]])
    assert np.isclose(iou_matrix(A, B)[0, 0], 50 / 150)
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60.0]])
    assert list(nms(boxes, np.array([0.9, 0.8, 0.7]), 0.5)) == [0, 2]
    gts = [np.array([[0, 0, 10, 10.0]]), np.array([[20, 20, 30, 30.0]])]
    dets = [(np.array([[0, 0, 10, 10.0], [40, 40, 50, 50]]), np.array([0.9, 0.95])),
            (np.array([[20, 20, 30, 30.0]]), np.array([0.8]))]
    # ranking: FP(0.95), TP(0.9), TP(0.8) -> precision at recall .5 = .5, at 1 = 2/3
    assert np.isclose(average_precision(dets, gts)["ap"], 0.5 * 2 / 3 + 0.5 * 2 / 3)


def test_kalman_tracks_parabola_and_is_consistent():
    rng = np.random.default_rng(0)
    dt, T = 1 / 60, 80
    t = np.arange(T) * dt
    truth = np.c_[100 + 300 * t, 500 - 600 * t + 0.5 * 900 * t ** 2]
    Z = [truth[k:k + 1] + rng.normal(0, 1.0, (1, 2)) for k in range(T)]
    Z[30] = np.zeros((0, 2))  # a missed detection
    Z[40] = np.vstack([Z[40], [[900, 900]]])  # clutter
    kf = BallKalman(dt, q=1e3, sigma_px=1.0)
    res = kf.run_multi(Z)
    err = np.linalg.norm(res.smoothed[3:, :2] - truth[3:], axis=1)
    assert np.median(err) < 0.6 and res.used.sum() >= T - 2
    F, Q = ca_matrices(dt, 1.0)
    assert np.allclose(Q, Q.T) and np.all(np.linalg.eigvalsh(Q) >= -1e-15)
    nis = np.nanmean(res.nis)
    assert 0.5 < nis < 4  # E[NIS] = 2 for a consistent filter


def test_savgol_matches_scipy_and_joint_angle():
    rng = np.random.default_rng(0)
    y = rng.normal(size=50).cumsum()
    ours = savgol_filter(y, 3, 2)
    ref = signal.savgol_filter(y, 7, 2, mode="interp")
    assert np.allclose(ours, ref, atol=1e-10)
    assert np.isclose(joint_angle(np.array([1.0, 0]), np.zeros(2), np.array([0, 1.0])), 90)


def test_logistic_newton_optimality():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    beta = np.array([1.0, -2.0, 0.5])
    y = (rng.random(400) < sigmoid(X @ beta + 0.3)).astype(float)
    m = LogisticRegression(lam=0.5, standardize=False).fit(X, y)
    A = np.c_[np.ones(400), X]
    g = A.T @ (sigmoid(A @ m.coef_) - y) + 0.5 * np.r_[0, m.coef_[1:]]
    assert np.abs(g).max() < 1e-6 and m.n_iter_ < 15


def test_auc_and_delong():
    rng = np.random.default_rng(0)
    y = rng.random(300) < 0.4
    s = y + rng.normal(0, 1, 300)
    brute = np.mean([(a > b) + 0.5 * (a == b) for a in s[y] for b in s[~y]])
    assert np.isclose(roc_auc(y, s), brute)
    d = delong_test(y, s, s + rng.normal(0, 2, 300))
    assert d["diff"] > 0 and d["p"] < 0.05
    # DeLong SE of a single AUC vs the Hanley-McNeil approximation (same ballpark)
    A, m, n = d["auc_a"], y.sum(), (~y).sum()
    q1, q2 = A / (2 - A), 2 * A * A / (1 + A)
    hm = np.sqrt((A * (1 - A) + (m - 1) * (q1 - A * A) + (n - 1) * (q2 - A * A)) / (m * n))
    se_a = (d["ci_a"][1] - d["ci_a"][0]) / (2 * 1.96)
    assert 0.7 < se_a / hm < 1.3
    _ = stats


def test_murphy_identity_for_binned_forecasts():
    rng = np.random.default_rng(0)
    p = rng.choice([0.05, 0.15, 0.55, 0.95], 2000)
    y = rng.random(2000) < p
    md = murphy_decomposition(y, p, n_bins=10)
    assert abs(md["remainder"]) < 1e-12
    assert np.isclose(md["brier"], brier(y, p))
