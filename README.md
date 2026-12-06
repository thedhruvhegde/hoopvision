# HoopVision

**Metric 3-D basketball shot tracking and make/miss prediction from a single smartphone video.**

EECS 442 (Computer Vision), University of Michigan, Fall 2026 · Dhruv Hegde

![HoopVision title slide](docs/slides/slide-01.png)

From one video taken by a phone on a tripod, HoopVision recovers:

- the ball's **3-D trajectory in metres**, with an uncertainty for every quantity;
- the **release**: height, speed, angle and time, plus elbow and knee angles from 2-D pose;
- the **rim-plane entry**: point, angle and speed;
- a **make probability**, computed from frames that end about 0.2 s *before* the ball reaches the rim.

There is no multi-camera rig, no calibration target and no known focal length. Instead, the system uses
three things it knows about the world: the regulation backboard calibrates the camera, the ball's known size
gives a rough depth, and gravity fixes the metric scale of the whole arc.

## Contents

- [Results at a glance](#results-at-a-glance)
- [Method](#method)
- [Repository layout](#repository-layout)
- [Installation and tests](#installation-and-tests)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Detailed results](#detailed-results)
- [Limitations](#limitations)
- [Presentation](#presentation)
- [Data and third-party material](#data-and-third-party-material)
- [References](#references)

## Results at a glance

| Question | Answer |
|---|---|
| How accurate is the rim-entry prediction 0.2 s early? (397 simulated shots with exact ground truth) | **6.6 cm** median error |
| How much does each physical prior help? | Gravity −84% error, air drag −75%, full self-calibration −69%, ball-size depth −31% |
| Does it work on real phone video? | 23/23 real shots fitted; gravity measured from the video alone is **10.27 m/s²** (within 5%); make/miss **AUC 0.81** |
| Can it call the shot before it arrives? | On real NBA tracking data (Kevin Durant), a live EKF reaches **AUC 0.87 at 0.2 s** before the rim, at 1.8 ms per frame |
| Does modelling drag matter? | Yes. A drag-free parabola makes Durant "miss long" (+2.1 in); with drag the bias vanishes (−0.2 in) |

## Method

![Pipeline](docs/slides/slide-05.png)

The pipeline has five stages, all implemented from first principles in NumPy. OpenCV is used only for drawing,
colour conversion and connected components.

**1. Calibrate from the backboard.** Backboard corners come from Canny edges, Hough lines refined by total least
squares, and homogeneous line intersections. A normalised DLT homography inside RANSAC gives the focal length
through the image of the absolute conic. A planar pose follows, with its two-fold ambiguity resolved. Finally,
Levenberg–Marquardt on SO(3) refines everything against the keypoints, the rim-edge geometry and a focal prior
taken from the video metadata:

$$
\boldsymbol\omega = (\mathbf K\mathbf K^{\top})^{-1},\qquad
\min_{\mathbf K,\mathbf R,\mathbf t}\ \sum_i \rho\!\left(\big\|\mathbf x_i-\pi(\mathbf K,\mathbf R,\mathbf t,\mathbf X_i)\big\|^2\right)
$$

**2. Detect the ball.** The detector intersects a colour mask with a motion mask against a temporal-median
background. Its diameter stays correct under motion blur because it comes from alpha-matte second moments.
Depth follows from the known ball size:

$$
\alpha = \frac{I-B}{\mathbf c-B},\qquad d = 4\sqrt{\lambda_{\min}(\Sigma_\alpha)},\qquad Z = \frac{fD}{d}
$$

**3. Track.** A constant-acceleration Kalman filter tracks the ball, with χ² innovation gating, multi-hypothesis
initialisation, RTS smoothing and backward extension:

$$
\mathbf s = [\mathbf p,\ \mathbf v,\ \mathbf a]^{\top},\qquad \boldsymbol\nu^{\top}\mathbf S^{-1}\boldsymbol\nu < \chi^2_{2,\,0.99}
$$

**4. Fit physics.** Gravity-fixed RANSAC seeds a ballistic LM fit that also uses the size-depth cue. That fit
then becomes the starting point for a quadratic-drag ODE fit, with exact sensitivities from the variational
equation:

$$
\ddot{\mathbf X} = \mathbf g - k\,\|\dot{\mathbf X}\|\,\dot{\mathbf X},\qquad \dot{\boldsymbol\Phi} = \mathbf A(t)\,\boldsymbol\Phi
$$

**5. Predict.** The fitted trajectory is intersected with the rim plane. Implicit differentiation gives the
covariance of the entry point $\mathbf e$ and angle $\theta$, and Monte Carlo sampling gives

$$
\Pr(\text{make}) = \Pr\!\left(\|\mathbf e\| < R - \frac{r_b}{\sin\theta}\right).
$$

**Live mode.** An extended Kalman filter on the same drag ODE updates $\Pr(\text{make})$ every frame:

$$
\hat{\mathbf s}_t = \hat{\mathbf s}_{t\mid t-1} + \mathbf K_t\big(\mathbf z_t - h(\hat{\mathbf s}_{t\mid t-1})\big)
$$

**Learned outcome model.** Physics features (entry offset, angle, speed, release) feed an L2 logistic regression
fitted by Newton/IRLS. It is evaluated with AUC (with DeLong confidence intervals), Brier score with the Murphy
decomposition, and expected calibration error.

## Repository layout

| Path | Contents |
|---|---|
| `hoopvision/geometry/` | Camera model and Jacobians, SO(3), RANSAC, DLT homography, IAC focal length, planar pose, conics, triangulation, session bundle adjustment |
| `hoopvision/optim/lm.py` | Levenberg–Marquardt: Nielsen damping, manifold retraction, robust IRLS, covariance |
| `hoopvision/vision/` | Filters, Canny, Hough + TLS, backboard keypoints, ball detector, IoU/NMS/AP |
| `hoopvision/tracking/` | Constant-acceleration Kalman filter, gating, NIS, RTS smoother |
| `hoopvision/pose/` | Savitzky–Golay derivatives, joint angles, release detection |
| `hoopvision/physics/` | Ballistic estimator, drag dynamics and sensitivities, rim entry, P(make) |
| `hoopvision/learning/` | Logistic regression, LRT, AUC/DeLong, Brier/Murphy, ECE, cluster bootstrap |
| `hoopvision/data/` | Shot simulator, renderer, SportVU loaders |
| `hoopvision/pipeline.py`, `evaluation.py` | End-to-end single-shot analysis; experiment harness and ablations |
| `hoopvision/calib_tools.py` | Focal prior from video metadata, manual-corner fallback, calibration QA image |
| `hoopvision/live/` | Streaming EKF and live P(make) |
| `hoopvision/analytics/` | League-scale SportVU shooting analytics |
| `hoopvision/app/` | Shooting-session app: segmentation, metrics, SQLite store, HTML reports |
| `hoopvision/realvideo/` | Adaptations for real third-party phone clips |
| `hoopvision/learned/` | YOLOv8 detectors and pose, DeepSportradar cross-check |
| `scripts/` | Every experiment, figure and report generator |
| `tests/` | 85 unit tests |
| `results/` | Committed metrics, calibrations and figures |
| `presentation/` | Deck build (figures, LaTeX equations, pptxgenjs) and the final slides PDF |

## Installation and tests

```bash
git clone https://github.com/thedhruvhegde/hoopvision.git
cd hoopvision
pip install -e ".[dev]"            # numpy, scipy, opencv-python-headless, matplotlib, pytest
pip install -e ".[learned]"        # optional: ultralytics + torch for the learned detectors
pytest -q
```

The tests check analytic Jacobians against finite differences and exact recovery of synthetic homographies, poses
and trajectories. They also cover drag sensitivities, Kalman/RTS consistency, blur-invariant ball sizing and
statistical identities (AUC, Brier/Murphy, Newton optimality). Tests that need optional weights or downloaded
images skip automatically.

## Reproducing the experiments

```bash
# Single-shot demo on a simulated shot
python scripts/demo.py --seed 0 --out results/demo

# Large-sample benchmark and ablations (~9 min with 4 workers)
python scripts/run_benchmark.py --sessions 16 --shots 25 --workers 4 --out results/benchmark

# Full vision stack on rendered pixels
python scripts/run_render_eval.py --shots 16 --workers 3 --out results/render_eval

# SportVU: download the public 2015-16 dump (see below) into data/sportvu_src/
python scripts/analyze_player_sportvu.py --archives data/sportvu_src/nba-movement-data/data/*OKC*.7z \
    --shots data/sportvu_src/nba-movement-data/data/shots/shots.csv --player 201142 --out results/durant
python scripts/player_report.py --shots results/durant/shots.json --name "Kevin Durant" --out results/durant
python scripts/live_analysis.py
python scripts/league_analysis.py --out results/league

# Your own session video
python -m hoopvision.calib_tools my_session.mov --out calib.json --qa qa.png
python -m hoopvision.app analyze my_session.mov --calib calib.json --db shots.db --player me --report session.html
python -m hoopvision.app report --db shots.db --player me --out trends.html
```

Building the slides needs Node.js, a LaTeX install (for the equations), and the Google Sans and JetBrains Mono
fonts, both under the SIL Open Font License:

```bash
python presentation/make_grid_assets.py && python presentation/make_math.py
FIG_THEME=paper python scripts/make_presentation_figures.py
cd presentation && npm install && npm run build
```

## Detailed results

### Accuracy and ablation (simulated, exact ground truth)

There are 16 sessions × 25 shots. Observation noise matches the measured noise of the vision stages. Predictions
are made a median of 0.21 s before the rim.

![Ablation](docs/slides/slide-07.png)

| Variant | Entry error, cm, median [IQR] | Entry angle error (°) | 3-D position error (cm) |
|---|---|---|---|
| **Full** (gravity + drag + size + LM calibration) | **6.6** [3.1, 13.2] | **0.36** | 7.0 |
| + session bundle adjustment | 6.6 [3.1, 13.4] | 0.35 | 6.6 |
| No drag model (parabola) | 26.8 [17.0, 38.9] | 1.57 | 11.7 |
| No gravity prior (size depth + free quadratic) | 41.7 [20.9, 79.3] | 5.46 | 12.1 |
| No apparent-size cue | 9.5 [4.1, 24.3] | 0.42 | 9.5 |
| Homography-only calibration | 21.4 [10.3, 49.3] | 1.17 | 25.6 |

| Make/miss model (leave-one-session-out) | Accuracy | AUC [95% CI] | Brier | ECE |
|---|---|---|---|---|
| Physics rule (disc) | 0.597 | 0.622 [0.578, 0.661] | 0.403 | 0.403 |
| Physics P(make), Monte Carlo | 0.511 | 0.750 [0.713, 0.784] | 0.331 | 0.344 |
| Location only (LR) | 0.670 | 0.728 [0.697, 0.766] | 0.210 | 0.037 |
| **Location + trajectory (LR)** | **0.768** | **0.836** [0.810, 0.864] | **0.161** | 0.038 |

Adding trajectory features improves AUC by 0.108 over location alone (DeLong p = 1e-6).

**Rendered full-vision evaluation.** The real detector, tracker and calibration run on rendered pixels:

- Ball detection AP@0.5 is 0.70 with the classical detector.
- The median tracking error is 0.35 px, and the Kalman filter removes all gross (>10 px) association errors.
- Release timing from pose is off by a median of 18 ms.
- The single-view entry error is 12.3 cm.
- With the robust backboard model, accurate calibrations go from 16/32 to 31/32 views.

### Real phone video

![Real video](docs/slides/slide-08.png)

The test set is 23 shots from 5 open-source tripod clips, labelled by eye:

- All 23 arcs fit, with 0.65 px reprojection error.
- Gravity estimated freely from video comes out at 10.27 m/s² (IQR 10.13–10.44), within 5% of 9.81.
- The same check caught one clip that had been sped up 2×.
- Physics P(make) separates makes from misses with AUC 0.81 [0.60, 0.96].

### Kevin Durant, SportVU 2015-16

![Durant](docs/slides/slide-09.png)

The data are 367 tracked jump shots (≥ 8 ft) from 44 OKC games, matched to the official shot chart. Refitting each
arc with the drag ODE removes the "misses long" bias of a parabola. Makes centre on the rim, and misses split
evenly between short and long.

### Live prediction

![Live](docs/slides/slide-10.png)

The streaming EKF updates P(make) at 1.8 ms per frame. AUC rises from 0.55 at 0.9 s before the rim to 0.87 at 0.2 s,
and 0.89 at the rim, with ECE ≤ 0.06.

### Extensions

| Module | What it does | Result |
|---|---|---|
| `app/` | Long tripod video → shots → per-shot metrics → SQLite → HTML coaching report | Synthetic: 28/28 shots found, no false detections |
| `analytics/` | 41,455 tracked jump shots, 412 players: empirical-Bayes precision, arc-based xFG, reliability | Arc metrics ~1.6× more reliable per shot, but no better at predicting second-half FG% (r 0.34 vs 0.30) |
| `learned/` | Fine-tuned YOLOv8n, basketball YOLO, YOLOv8n-pose, DeepSportradar cross-check | Ball AP@0.5 0.95 vs 0.62, but 3-D error not better (13.3 vs 11.7 cm, n.s.); focal agrees to 0.05% |

## Limitations

![What fell short](docs/slides/slide-11.png)

- **Automatic board detection failed on every real clip.** Fences and a non-regulation board fooled it, so the
  corners were placed by hand. A learned keypoint head is the clearest next step.
- **Real-video probabilities are under-confident.** They include uncertainty in the arc fit but not in the
  calibration, which is 10–40 cm at the rim. The ranking (AUC 0.81) is still good.
- **The real-video set is small** (23 shots), so its confidence intervals are wide.
- **A better detector is not automatically better 3-D.** The learned detector's boxes run about 4% small,
  which biases depth.

## Presentation

The final slides are in [`presentation/HoopVision_slides.pdf`](presentation/HoopVision_slides.pdf). Every slide
is below.

| | |
|---|---|
| ![1](docs/slides/slide-01.png) | ![2](docs/slides/slide-02.png) |
| ![3](docs/slides/slide-03.png) | ![4](docs/slides/slide-04.png) |
| ![5](docs/slides/slide-05.png) | ![6](docs/slides/slide-06.png) |
| ![7](docs/slides/slide-07.png) | ![8](docs/slides/slide-08.png) |
| ![9](docs/slides/slide-09.png) | ![10](docs/slides/slide-10.png) |
| ![11](docs/slides/slide-11.png) | ![12](docs/slides/slide-12.png) |
| ![13](docs/slides/slide-13.png) | ![14](docs/slides/slide-14.png) |
| ![15](docs/slides/slide-15.png) | ![16](docs/slides/slide-16.png) |
| ![17](docs/slides/slide-17.png) | |

## Data and third-party material

- **SportVU tracking (2015-16)** comes from the public archive at
  [sealneaward/nba-movement-data](https://github.com/sealneaward/nba-movement-data). Download it into
  `data/sportvu_src/`. Raw data is not committed.
- **Real phone clips** come from [chonyy/basketball-shot-detection](https://github.com/chonyy/basketball-shot-detection)
  and [chonyy/AI-basketball-analysis](https://github.com/chonyy/AI-basketball-analysis). They are used for
  non-commercial academic evaluation only. The videos are **not redistributed**; only annotations, calibrations
  and metrics are committed, and the slides show a single still frame for illustration.
- **DeepSportradar** is used for a calibration cross-check (Van Zandycke et al., 2022).
- **YOLOv8** comes from [Ultralytics](https://github.com/ultralytics/ultralytics). Model weights are not committed.
- **Fonts:** Google Sans and JetBrains Mono, both SIL Open Font License.

## References

1. R. Hartley and A. Zisserman. *Multiple View Geometry in Computer Vision*, 2nd ed. Cambridge University Press, 2004.
2. Z. Zhang. A flexible new technique for camera calibration. *IEEE TPAMI* 22(11), 2000.
3. M. A. Fischler and R. C. Bolles. Random sample consensus. *Comm. ACM* 24(6), 1981.
4. J. Canny. A computational approach to edge detection. *IEEE TPAMI* 8(6), 1986.
5. R. E. Kalman. A new approach to linear filtering and prediction problems. *J. Basic Engineering* 82(1), 1960.
6. H. E. Rauch, F. Tung and C. T. Striebel. Maximum likelihood estimates of linear dynamic systems. *AIAA J.* 3(8), 1965.
7. J. J. Moré. The Levenberg–Marquardt algorithm: implementation and theory. *Numerical Analysis*, LNM 630, 1978.
8. R. Halíř and J. Flusser. Numerically stable direct least squares fitting of ellipses. *WSCG*, 1998.
9. N. Owens, C. Harris and C. Stennett. Hawk-Eye tennis system. *VIE*, 2003.
10. P. J. Brancazio. Physics of basketball. *American Journal of Physics* 49(4), 1981.
11. G. Van Zandycke et al. DeepSportradar-v1. *ACM MMSports*, 2022.
12. J. Redmon et al. You only look once. *CVPR*, 2016.
13. G. Jocher, A. Chaurasia and J. Qiu. Ultralytics YOLOv8, 2023.
14. T.-Y. Lin et al. Microsoft COCO. *ECCV*, 2014.
15. E. R. DeLong, D. M. DeLong and D. L. Clarke-Pearson. Comparing the areas under correlated ROC curves. *Biometrics* 44(3), 1988.
16. G. W. Brier. Verification of forecasts expressed in terms of probability. *Monthly Weather Review* 78(1), 1950.

## License

MIT. See [LICENSE](LICENSE).
