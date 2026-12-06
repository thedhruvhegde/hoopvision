r"""Live (streaming) in-flight trajectory estimation and make/miss prediction.

Modules
-------
``dynamics``     RK4 flow of the quadratic-drag ODE together with its exact
                 state-transition matrix (variational equation), the discrete
                 process-noise model and the rim-plane crossing with its
                 implicit-function Jacobian.
``models``       Measurement models: 3-D points (SportVU) and calibrated-camera
                 pixels (+ optional apparent diameter).
``estimator``    ``DragEKF`` (extended Kalman filter on the 6-D drag state,
                 Joseph update, chi^2 gating, optional iterated update) and
                 ``RecursiveGaussNewton`` (information-form, relinearising
                 batch MAP after every observation).
``predictor``    ``LiveMakePredictor``: ingests one observation at a time and
                 returns the state, covariance, rim-entry prediction, physics
                 P(make) and calibrated P(make) after every observation.
``calibration``  Time-to-rim dependent logistic calibration map.
``metrics``      Horizon metrics, bootstrap CIs, decision times, information.
``datasets``     Durant SportVU arcs and synthetic phone-video streams.
"""
from .dynamics import flow, process_noise, rim_entry_prediction  # noqa: F401
from .estimator import DragEKF, RecursiveGaussNewton  # noqa: F401
from .models import PixelModel, Point3DModel  # noqa: F401
from .predictor import LiveMakePredictor, LiveOutput  # noqa: F401
