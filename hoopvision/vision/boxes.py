r"""Bounding boxes: IoU, (soft) non-maximum suppression, and average precision.

IoU(A, B) = |A cap B| / |A cup B| = I / (|A| + |B| - I) for axis-aligned boxes
(x0, y0, x1, y1).  For tiny objects like a 20 px ball IoU is very sensitive to
localisation error: a shift of delta px of a w x w box gives
        IoU = (w - delta) / (w + delta)   (1-D shift),
so a 4 px error on a 20 px ball already costs IoU 0.67.  We therefore also
report AP under a centre-distance criterion.

Greedy NMS: repeatedly keep the highest-scoring box and discard others with
IoU > tau.  Soft-NMS (Bodla et al. 2017) instead decays scores
s_i <- s_i exp(-IoU^2 / sigma).

Average precision (PASCAL VOC "all-point" / COCO 101-point): sort detections
by score, mark TP/FP by greedy matching to unmatched ground truth at IoU >= tau,
compute precision p(r) and the monotone envelope p_interp(r) = max_{r'>=r} p(r'),
and integrate  AP = int_0^1 p_interp(r) dr .
"""
from __future__ import annotations

import numpy as np


def area(b: np.ndarray) -> np.ndarray:
    b = np.atleast_2d(b)
    return np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)


def iou_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A, B = np.atleast_2d(A), np.atleast_2d(B)
    x0 = np.maximum(A[:, None, 0], B[None, :, 0])
    y0 = np.maximum(A[:, None, 1], B[None, :, 1])
    x1 = np.minimum(A[:, None, 2], B[None, :, 2])
    y1 = np.minimum(A[:, None, 3], B[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    return inter / (area(A)[:, None] + area(B)[None, :] - inter + 1e-12)


def giou(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Generalised IoU (Rezatofighi et al. 2019): IoU - |C \\ (A cup B)| / |C|,
    C the smallest enclosing box; a smooth, non-zero signal for disjoint boxes
    (used as a box-regression loss when fine-tuning the detector)."""
    I = iou_matrix(A, B)
    cx0 = np.minimum(A[:, None, 0], B[None, :, 0]); cy0 = np.minimum(A[:, None, 1], B[None, :, 1])
    cx1 = np.maximum(A[:, None, 2], B[None, :, 2]); cy1 = np.maximum(A[:, None, 3], B[None, :, 3])
    Cc = (cx1 - cx0) * (cy1 - cy0)
    inter = I * (area(A)[:, None] + area(B)[None, :]) / (1 + I)
    union = area(A)[:, None] + area(B)[None, :] - inter
    return I - (Cc - union) / (Cc + 1e-12)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.5) -> np.ndarray:
    order = np.argsort(-scores)
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        ious = iou_matrix(boxes[i], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thr]
    return np.array(keep, dtype=int)


def soft_nms(boxes: np.ndarray, scores: np.ndarray, sigma: float = 0.5, score_thr: float = 1e-3):
    s = scores.astype(float).copy()
    idx = np.arange(len(s))
    keep = []
    while len(idx):
        j = int(np.argmax(s[idx]))
        i = idx[j]
        keep.append(i)
        idx = np.delete(idx, j)
        if not len(idx):
            break
        ov = iou_matrix(boxes[i], boxes[idx])[0]
        s[idx] *= np.exp(-ov ** 2 / sigma)
        idx = idx[s[idx] > score_thr]
    return np.array(keep, dtype=int), s


def average_precision(dets: list[tuple[np.ndarray, np.ndarray]], gts: list[np.ndarray],
                      iou_thr: float = 0.5, method: str = "all", center_dist: float | None = None) -> dict:
    """dets[i] = (boxes (n,4), scores (n,)) for image i; gts[i] = (m,4)."""
    records, n_gt = [], 0
    for (db, ds), gb in zip(dets, gts):
        gb = np.atleast_2d(gb) if len(gb) else np.zeros((0, 4))
        n_gt += len(gb)
        used = np.zeros(len(gb), bool)
        for k in np.argsort(-ds):
            tp = False
            if len(gb):
                if center_dist is None:
                    ov = iou_matrix(db[k], gb)[0]
                    ov[used] = -1
                    j = int(np.argmax(ov))
                    tp = ov[j] >= iou_thr
                else:
                    c = 0.5 * (db[k, :2] + db[k, 2:])
                    cg = 0.5 * (gb[:, :2] + gb[:, 2:])
                    dd = np.linalg.norm(cg - c, axis=1)
                    dd[used] = np.inf
                    j = int(np.argmin(dd))
                    tp = dd[j] <= center_dist
                if tp:
                    used[j] = True
            records.append((ds[k], tp))
    if not records:
        return {"ap": 0.0, "precision": np.array([]), "recall": np.array([])}
    records.sort(key=lambda r: -r[0])
    tp = np.cumsum([r[1] for r in records])
    fp = np.cumsum([not r[1] for r in records])
    rec = tp / max(n_gt, 1)
    prec = tp / np.maximum(tp + fp, 1e-12)
    mrec = np.concatenate([[0], rec, [1]])
    mpre = np.concatenate([[1], prec, [0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]  # monotone envelope
    if method == "coco":
        rs = np.linspace(0, 1, 101)
        ap = float(np.mean([mpre[np.searchsorted(mrec, r, side="left")] if r <= rec[-1] else 0 for r in rs]))
    else:
        i = np.flatnonzero(mrec[1:] != mrec[:-1])
        ap = float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))
    return {"ap": ap, "precision": prec, "recall": rec}
