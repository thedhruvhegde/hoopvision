"""2-D human pose (COCO-17 keypoints) with a pretrained YOLOv8-pose network, and shooter selection.

The keypoint order of the network is the COCO order used by ``hoopvision.pose.kinematics``
(nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles), so its output can be passed
straight to ``detect_release`` / ``shot_kinematics``.  Low-confidence keypoints are set to NaN
(``savgol_filter`` interpolates them; ``detect_release`` treats them as unknown).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .detector import _set_threads
from .weights import DEFAULT_IMGSZ, find_weights


@dataclass
class Person:
    box: np.ndarray      # x0, y0, x1, y1
    keypoints: np.ndarray  # (17, 2) pixels, NaN where kp_conf < threshold
    kp_conf: np.ndarray  # (17,)
    score: float


class PoseEstimator:
    def __init__(self, model: str = "pose", conf: float = 0.25, kp_conf: float = 0.3,
                 imgsz: int | None = None, threads: int | None = 2):
        _set_threads(threads)
        from ultralytics import YOLO
        path = find_weights(model)
        if path is None:
            raise FileNotFoundError(f"no weights for {model!r}; see results/learned/SOURCES.md")
        self.path, self.model = path, YOLO(path)
        self.conf, self.kp_conf = conf, kp_conf
        self.imgsz = imgsz or DEFAULT_IMGSZ.get(model, 1280)

    def __call__(self, bgr: np.ndarray) -> list[Person]:
        r = self.model.predict(bgr, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
        if r.keypoints is None or len(r.boxes) == 0:
            return []
        xy = r.keypoints.xy.cpu().numpy()
        kc = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else np.ones(xy.shape[:2])
        out = []
        for b, s, k, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), xy, kc):
            k = k.astype(float).copy()
            k[c < self.kp_conf] = np.nan
            out.append(Person(b.astype(float), k, c.astype(float), float(s)))
        return out


def _box_dist(box: np.ndarray, p: np.ndarray) -> float:
    dx = max(box[0] - p[0], 0.0, p[0] - box[2])
    dy = max(box[1] - p[1], 0.0, p[1] - box[3])
    return float(np.hypot(dx, dy))


def _iou(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    i = max(x1 - x0, 0) * max(y1 - y0, 0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def select_shooter(people: list[Person], ball_uv: np.ndarray | None, prev_box: np.ndarray | None,
                   max_rel_dist: float = 0.6) -> Person | None:
    """The person nearest the ball: distance from the ball centre to the person's box (0 inside),
    ties broken by the nearer wrist.  Without a ball position, keep the previous shooter (max IoU).
    Rejects a person whose box is more than `max_rel_dist` box heights from the ball."""
    if not people:
        return None
    if ball_uv is not None and np.all(np.isfinite(ball_uv)):
        def cost(p):
            h = max(p.box[3] - p.box[1], 1.0)
            wr = p.keypoints[[9, 10]]
            dw = np.nanmin(np.linalg.norm(wr - ball_uv, axis=1)) if np.isfinite(wr).any() else h
            return _box_dist(p.box, ball_uv) / h + 0.1 * dw / h
        best = min(people, key=cost)
        if _box_dist(best.box, ball_uv) / max(best.box[3] - best.box[1], 1.0) <= max_rel_dist:
            return best
    if prev_box is not None:
        best = max(people, key=lambda p: _iou(p.box, prev_box))
        if _iou(best.box, prev_box) > 0.3:
            return best
    return None


def shooter_keypoints(frames, estimator: PoseEstimator, ball_uv: np.ndarray | None = None):
    """Per-frame keypoints of the person nearest the ball.

    frames : list of BGR images;  ball_uv : (T, 2) ball centres (NaN when unknown) or None.
    Returns (kps (T,17,2) NaN where no shooter / keypoint not confident, conf (T,17), boxes (T,4)).
    """
    T = len(frames)
    kps, conf, boxes = np.full((T, 17, 2), np.nan), np.zeros((T, 17)), np.full((T, 4), np.nan)
    prev = None
    for k, f in enumerate(frames):
        b = None if ball_uv is None else np.asarray(ball_uv[k], float)
        p = select_shooter(estimator(f), b, prev)
        if p is not None:
            kps[k], conf[k], boxes[k], prev = p.keypoints, p.kp_conf, p.box, p.box
    return kps, conf, boxes


COCO_SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12),
                 (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]


def draw_pose(img: np.ndarray, kps: np.ndarray, color=(0, 255, 0), thickness: int = 2) -> np.ndarray:
    """Draw one COCO-17 skeleton (NaN keypoints skipped) on a copy of img."""
    import cv2
    out = img.copy()
    for i, j in COCO_SKELETON:
        if np.all(np.isfinite(kps[[i, j]])):
            cv2.line(out, tuple(np.round(kps[i]).astype(int)), tuple(np.round(kps[j]).astype(int)),
                     color, thickness, cv2.LINE_AA)
    for p in kps:
        if np.all(np.isfinite(p)):
            cv2.circle(out, tuple(np.round(p).astype(int)), thickness + 1, (0, 0, 255), -1, cv2.LINE_AA)
    return out
