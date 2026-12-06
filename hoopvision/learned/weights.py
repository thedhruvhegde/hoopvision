"""Where the learned models' weight files live (they are NOT shipped in the repo, except our fine-tune).

Each model has a short name.  ``find_weights(name)`` returns the first existing file among

1. ``$HOOPVISION_WEIGHTS/<file>`` (a directory you choose),
2. ``<repo>/results/learned/weights/<file>``,
3. ``data/learned_src/<relative path>`` (where the provenance-checked downloads were put),

or None.  Sources and licences: results/learned/SOURCES.md.
"""
from __future__ import annotations

import os

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_SRC = os.environ.get("HOOPVISION_LEARNED_SRC", "data/learned_src")

# name -> (file name, relative path under learned_src, label map {model class name -> our label})
REGISTRY = {
    # Ultralytics YOLOv8n, COCO-pretrained (80 classes; class 32 = "sports ball")
    "coco": ("yolov8n.pt", "weights_official/yolov8n.pt", {"sports ball": "ball"}),
    "coco_s": ("yolov8s.pt", "weights_official/yolov8s.pt", {"sports ball": "ball"}),
    # Ultralytics YOLOv8n-pose, COCO-keypoints pretrained (17 keypoints, person only)
    "pose": ("yolov8n-pose.pt", "weights_official/yolov8n-pose.pt", {"person": "person"}),
    # third-party YOLOv8 trained on real basketball + hoop images (avishah3/AI-Basketball-Shot-Detection-Tracker)
    "basketball": ("basketball_avishah3.pt", "avishah3/best.pt", {"Basketball": "ball", "Basketball Hoop": "rim"}),
    # ours: yolov8n COCO weights fine-tuned on the synthetic export (scripts/learned_train.py)
    "finetuned": ("finetuned_yolov8n.pt", None, {"ball": "ball", "rim": "rim", "backboard": "backboard"}),
}

DEFAULT_IMGSZ = {"coco": 1280, "coco_s": 1280, "pose": 1280, "basketball": 1280, "finetuned": 960}


def find_weights(name: str) -> str | None:
    """Path of the weight file for a registered model name (or an existing path), else None."""
    if name not in REGISTRY:
        return name if os.path.isfile(name) else None
    fname, rel, _ = REGISTRY[name]
    cands = []
    if os.environ.get("HOOPVISION_WEIGHTS"):
        cands.append(os.path.join(os.environ["HOOPVISION_WEIGHTS"], fname))
    cands.append(os.path.join(_REPO, "results", "learned", "weights", fname))
    if rel:
        cands.append(os.path.join(_SRC, rel))
    for c in cands:
        if os.path.isfile(c):
            return c
    return None


def label_map(name: str) -> dict | None:
    return REGISTRY[name][2] if name in REGISTRY else None


def available() -> dict:
    """{name: path or None} for every registered model."""
    return {n: find_weights(n) for n in REGISTRY}


def have_torch() -> bool:
    try:
        import torch  # noqa: F401
        import ultralytics  # noqa: F401
        return True
    except Exception:  # pragma: no cover - depends on the environment
        return False
