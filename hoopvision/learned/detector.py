"""YOLO (Ultralytics) detectors that return hoopvision ``Detection`` objects.

A box (x0, y0, x1, y1) becomes ``Detection(box, center, diameter, blur_len, blur_dir, score, label)``
with center = box centre, diameter = the SHORT box side (motion blur stretches the box only along
the motion, so the short side approximates the ball diameter), blur_len = long side - short side,
blur_dir = 0 (horizontal) or pi/2 (vertical).  The diameter from a box is coarser than the
classical alpha-matte moments estimate (it is quantised by the network's box regression), which
matters for the size -> depth cue Z = f D / d.
"""
from __future__ import annotations

import numpy as np

from ..vision.ball_detector import Detection
from .weights import DEFAULT_IMGSZ, find_weights, label_map

_THREADS_SET = False


def _set_threads(n: int | None):
    global _THREADS_SET
    if n is not None and not _THREADS_SET:
        import torch
        torch.set_num_threads(n)
        _THREADS_SET = True


def boxes_to_detections(xyxy, scores, labels, size_scale: float = 1.0) -> list[Detection]:
    """size_scale multiplies the ball diameter (short box side) to remove a detector's box-size bias."""
    out = []
    for b, s, lab in zip(np.asarray(xyxy, float).reshape(-1, 4), scores, labels):
        w, h = b[2] - b[0], b[3] - b[1]
        d = float(min(w, h)) * (size_scale if lab == "ball" else 1.0)
        out.append(Detection(b.copy(), 0.5 * (b[:2] + b[2:]), d, float(max(max(w, h) - min(w, h), 0.0)),
                             0.0 if w >= h else float(np.pi / 2), float(s), lab))
    out.sort(key=lambda x: -x.score)
    return out


def motion_gate(dets: list[Detection], roi_mask: np.ndarray) -> list[Detection]:
    """Drop ball boxes that contain no moving pixel (roi_mask = |I - background| > thr)."""
    H, W = roi_mask.shape[:2]
    keep = []
    for d in dets:
        x0, y0, x1, y1 = np.clip(np.round(d.box).astype(int), 0, [W - 1, H - 1, W, H])
        if d.label != "ball" or roi_mask[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)].any():
            keep.append(d)
    return keep


class LearnedDetector:
    """Callable ball (+ rim) detector usable as ``pipeline.analyze_shot(..., detector=...)``.

    model   : registered name ("finetuned", "basketball", "coco", "coco_s") or a .pt path
    labels  : which of our labels ("ball", "rim", "backboard") ``__call__`` returns; the pipeline
              tracker treats every returned detection as a ball candidate, so keep ("ball",) there
    conf    : score threshold for ``__call__``; ``detect_all`` takes its own (low, for AP curves)
    motion_gate : when the pipeline passes ``roi_mask`` (|I - background| > thr), drop ball boxes
              that contain no moving pixel (static ball-coloured clutter)
    size_scale : multiplies the ball diameter (box short side); set it to 1 / (1 + bias) with the
              detector's median box-size bias measured on held-out labelled frames (the size -> depth
              cue Z = f D / d is directly biased by it; see results/learned/report.md)
    """

    def __init__(self, model: str = "finetuned", conf: float = 0.15, imgsz: int | None = None,
                 labels=("ball",), motion_gate: bool = True, class_map: dict | None = None,
                 threads: int | None = 2, size_scale: float = 1.0):
        _set_threads(threads)
        from ultralytics import YOLO
        path = find_weights(model)
        if path is None:
            raise FileNotFoundError(f"no weights for {model!r}; see results/learned/SOURCES.md")
        self.name, self.path = model, path
        self.model = YOLO(path)
        self.class_map = class_map or label_map(model) or {"ball": "ball", "rim": "rim"}
        self.conf, self.labels, self.motion_gate, self.size_scale = conf, tuple(labels), motion_gate, size_scale
        self.imgsz = imgsz or DEFAULT_IMGSZ.get(model, 1280)
        self.cache: dict | None = None  # id(frame) -> raw detections (see analysis.py)
        names = self.model.names
        self._keep = {int(i): self.class_map[n] for i, n in names.items() if n in self.class_map}

    def detect_all(self, bgr: np.ndarray, conf: float | None = None) -> list[Detection]:
        """All mapped classes (ball/rim/...) above `conf`, best first; no motion gating."""
        if self.cache is not None and id(bgr) in self.cache:
            dets = self.cache[id(bgr)]
        else:
            c = min(conf if conf is not None else self.conf, self.conf)
            r = self.model.predict(bgr, conf=c, imgsz=self.imgsz, verbose=False, max_det=50)[0]
            cls = r.boxes.cls.cpu().numpy().astype(int)
            keep = np.array([k in self._keep for k in cls], bool)
            dets = boxes_to_detections(r.boxes.xyxy.cpu().numpy()[keep], r.boxes.conf.cpu().numpy()[keep],
                                       [self._keep[k] for k in cls[keep]], self.size_scale)
            if self.cache is not None:
                self.cache[id(bgr)] = dets
        thr = conf if conf is not None else self.conf
        return [d for d in dets if d.score >= thr]

    def __call__(self, bgr: np.ndarray, roi_mask: np.ndarray | None = None, background=None) -> list[Detection]:
        dets = [d for d in self.detect_all(bgr) if d.label in self.labels]
        if self.motion_gate and roi_mask is not None:
            dets = motion_gate(dets, roi_mask)
        return dets


def best_ball(dets: list[Detection]) -> np.ndarray:
    """Centre of the highest-scoring ball detection, or NaNs."""
    for d in dets:
        if d.label == "ball":
            return d.center
    return np.full(2, np.nan)
