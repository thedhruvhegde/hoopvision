"""Fast synthetic tests of the live (streaming) estimator and predictor."""
import numpy as np
from scipy import stats

from hoopvision import constants as C
from hoopvision.geometry.camera import Camera
from hoopvision.geometry.lie import look_at
from hoopvision.live import DragEKF, LiveMakePredictor, PixelModel, Point3DModel, RecursiveGaussNewton
from hoopvision.live.calibration import TimeCalibrator, base_features
from hoopvision.live.dynamics import flow, rim_entry_prediction
from hoopvision.live.estimator import gauss_newton_batch
from hoopvision.live.metrics import decision_times
from hoopvision.physics.drag_fit import entry_drag, integrate_sensitivity

from hoopvision.physics.dynamics import aim_with_drag

_X0 = np.array([0.4, 6.4, 2.4])
THETA = np.r_[_X0, aim_with_drag(_X0, C.RIM_CENTER, 47.0)]   # a ~6.4 m jump shot aimed at the rim centre


def _truth(ts):
    X, V, _ = integrate_sensitivity(THETA, ts)
    return X, V


def test_flow_and_transition_matrix_match_reference():
    s, Phi = flow(THETA, 0.83)
    X, V, P = integrate_sensitivity(THETA, [0.83])
    assert np.abs(s - np.r_[X[0], V[0]]).max() < 1e-7
    assert np.abs(Phi - P[0]).max() < 1e-7
    # Phi against central finite differences of the flow
    eps = 1e-6
    Jn = np.column_stack([(flow(THETA + eps * e, 0.83, with_phi=False)[0] - flow(THETA - eps * e, 0.83, with_phi=False)[0])
                          / (2 * eps) for e in np.eye(6)])
    assert np.abs(Jn - Phi).max() < 1e-6


def test_rim_prediction_matches_entry_drag_and_jacobian():
    ent, J = entry_drag(THETA)
    r = rim_entry_prediction(THETA)
    assert abs(r.ttr - ent.tau) < 1e-6 and np.abs(r.point - ent.point).max() < 1e-6
    assert abs(np.degrees(r.angle) - ent.angle_deg) < 1e-5
    assert np.abs(r.J[:3] - J).max() < 1e-5
    eps = 1e-6
    Jn = np.column_stack([(np.r_[rim_entry_prediction(THETA + eps * e).point[:2], rim_entry_prediction(THETA + eps * e).ttr]
                           - np.r_[rim_entry_prediction(THETA - eps * e).point[:2], rim_entry_prediction(THETA - eps * e).ttr])
                          / (2 * eps) for e in np.eye(6)])
    assert np.abs(Jn - r.J[[0, 1, 3]]).max() < 1e-4


def test_rim_prediction_backward_after_crossing():
    """A state just past the rim plane recovers the same crossing (ttr < 0) by backward integration."""
    r = rim_entry_prediction(THETA)
    s_after = flow(THETA, r.ttr + 0.03, with_phi=False)[0]
    rb = rim_entry_prediction(s_after, np.eye(6) * 1e-6)
    assert rb.reaches and rb.passed and abs(rb.ttr + 0.03) < 1e-6
    assert np.abs(rb.point - r.point).max() < 1e-6 and abs(rb.angle - r.angle) < 1e-7


def test_streaming_ekf_converges_to_batch_fit():
    rng = np.random.default_rng(0)
    ts = np.arange(0, 1.0, 1 / 25)
    X, V = _truth(ts)
    Z = X + rng.normal(0, 0.03, X.shape)
    ekf = DragEKF(Point3DModel(0.03), q=0.0, n_init=3)
    rgn = RecursiveGaussNewton(Point3DModel(0.03), n_init=3)
    for t, z in zip(ts, Z):
        ekf.step(t, z)
        rgn.step(t, z)
    sb, Pb, _ = gauss_newton_batch(Point3DModel(0.03), ts, list(Z), ekf.s, ts[-1])
    sd = np.sqrt(np.diag(Pb))
    assert np.all(np.abs(ekf.s - sb) < 0.02 * sd)          # EKF = one-pass GN, far below the noise
    assert np.all(np.abs(rgn.s - sb) < 1e-3 * sd)          # recursive GN = batch MAP
    Dn = 1 / np.sqrt(np.diag(Pb))
    assert np.abs(Dn[:, None] * (ekf.P - Pb) * Dn[None]).max() < 0.02   # information-form equivalence


def test_ekf_nees_nis_consistency_3d():
    """Monte Carlo: time-averaged NEES ~ chi2(6), NIS ~ chi2(3) within 99% bounds."""
    rng = np.random.default_rng(1)
    ts = np.arange(0, 1.0, 1 / 25)
    X, V = _truth(ts)
    S_true = np.c_[X, V]
    nees, nis = [], []
    n_runs = 40
    for _ in range(n_runs):
        Z = X + rng.normal(0, 0.03, X.shape)
        ekf = DragEKF(Point3DModel(0.03), q=0.0, n_init=3, gate_prob=1 - 1e-12)
        run_nees = []
        for k, (t, z) in enumerate(zip(ts, Z)):
            st = ekf.step(t, z)
            if st == "update":
                nis.append(ekf.last_nis)
            if ekf.initialised:
                e = ekf.s - S_true[k]
                run_nees.append(e @ np.linalg.solve(ekf.P, e))
        nees.append(np.mean(run_nees[-10:]))
    m_nees = np.mean(nees)          # average of n_runs independent final-window NEES (each ~6 on average)
    lo, hi = stats.chi2.ppf([0.005, 0.995], 6 * n_runs) / n_runs
    assert lo * 0.8 < m_nees < hi * 1.2   # small allowance: window-averaged NEES is correlated in time
    N = len(nis)
    lo, hi = stats.chi2.ppf([0.005, 0.995], 3 * N) / N
    assert lo < np.mean(nis) < hi


def _test_camera():
    eye = np.array([7.0, 6.0, 1.5])
    R, t = look_at(eye, np.array([0.0, 3.0, 2.8]))
    return Camera(Camera.intrinsics(1000.0, 640, 360), R, t, 1280, 720)


def test_pixel_ekf_consistency_and_accuracy():
    rng = np.random.default_rng(2)
    cam = _test_camera()
    ts = np.arange(0, 1.15, 1 / 60)
    X, V = _truth(ts)
    uv, Zc = cam.project(X, return_depth=True)
    assert np.all((uv > 0).all(1) & (uv[:, 0] < 1280) & (uv[:, 1] < 720))
    d = cam.f * C.BALL_DIAMETER / Zc
    nis, nees = [], []
    for _ in range(6):
        z = np.column_stack([uv + rng.normal(0, 0.8, uv.shape), d + rng.normal(0, 1.0, len(d))])
        pred = LiveMakePredictor(DragEKF(PixelModel(cam, 0.8, 1.0), q=0.0, n_init=8, iterations=2))
        for k, (t, zz) in enumerate(zip(ts, z)):
            o = pred.update(t, zz)
            if o.status == "update":
                nis.append(o.nis / o.nis_dof)
        e = o.state - np.r_[X[-1], V[-1]]
        nees.append(e @ np.linalg.solve(o.cov, e))
        assert o.rim.passed or o.rim.reaches
    assert 0.8 < np.mean(nis) < 1.2
    assert np.mean(nees) < 3 * 6
    # timing: the whole update (EKF + rim propagation + MC probability) fits a 60 fps frame
    ms = [h.compute_ms for h in pred.history if h.ready]
    assert np.median(ms) < 16.7


def test_gating_rejects_gross_outlier():
    rng = np.random.default_rng(3)
    ts = np.arange(0, 0.8, 1 / 25)
    X, _ = _truth(ts)
    Z = X + rng.normal(0, 0.03, X.shape)
    Z[10] += np.array([0.0, 0.0, 1.0])     # 1 m glitch
    ekf = DragEKF(Point3DModel(0.03), q=0.0, n_init=3)
    st = [ekf.step(t, z) for t, z in zip(ts, Z)]
    assert st[10] == "rejected" and st[11] == "update"


def test_physics_probability_and_calibrator_shapes():
    pred = LiveMakePredictor(DragEKF(Point3DModel(0.03), q=0.0, n_init=3))
    ts = np.arange(0, 1.0, 1 / 25)
    X, _ = _truth(ts)
    rng = np.random.default_rng(4)
    for t, z in zip(ts, X + rng.normal(0, 0.005, X.shape)):
        o = pred.update(t, z)
    # this arc is aimed at the rim centre: late in flight the physics P(make) must be high
    assert o.p_phys > 0.9 and o.p_disc > 0.9 and o.p_committed > 0.9
    F = np.array([h.features() for h in pred.history if h.ready])
    y = (np.arange(len(F)) % 2).astype(float)
    cal = TimeCalibrator(10.0).fit(F, y)
    p = cal.predict(F)
    assert p.shape == (len(F),) and np.all((p > 0) & (p < 1))
    assert len(base_features(0.5, None)) == F.shape[1]


def test_decision_times_lock_and_first_crossing():
    ts = [np.array([0.0, 0.1, 0.2, 0.3, 0.4])]
    ps = [np.array([0.5, 0.95, 0.85, 0.92, 0.97])]
    d = decision_times(ts, ps, np.array([0.5]), np.array([1]), 0.1, 0.9)
    assert d["lock_call"][0] == 1 and abs(d["lock_lead"][0] - 0.2) < 1e-12
    assert d["first_call"][0] == 1 and abs(d["first_lead"][0] - 0.4) < 1e-12
