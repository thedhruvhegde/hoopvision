#!/usr/bin/env python3
"""Export rendered synthetic frames as a YOLO dataset (ball, rim, backboard) + keypoints.

    python scripts/export_yolo_dataset.py --shots 200 --every 3 --out data/yolo_synth

Writes images/{train,val}/*.jpg, labels/{train,val}/*.txt in YOLO format
("cls cx cy w h", normalised) and a dataset.yaml.  Backboard boxes also get
YOLO-pose keypoints (the 8 detectable board keypoints, visibility 2), so the
same export trains the learned keypoint head.  Use it to pre-train, then
fine-tune on your own labelled frames (CVAT / Label Studio export to YOLO).
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hoopvision import constants as C  # noqa: E402
from hoopvision.data.render import render_shot  # noqa: E402
from hoopvision.data.synthetic import ShooterProfile, sample_camera, sample_shot  # noqa: E402

CLASSES = ["ball", "rim", "backboard"]


def yolo_line(cls, box, W, H, kps=None):
    x0, y0, x1, y1 = np.clip(box, [0, 0, 0, 0], [W, H, W, H])
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    s = f"{cls} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}"
    if kps is not None:
        s += "".join(f" {u / W:.6f} {v / H:.6f} 2" for u, v in kps)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=100)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--out", default="data/yolo_synth")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    for sp in ("train", "val"):
        os.makedirs(f"{a.out}/images/{sp}", exist_ok=True)
        os.makedirs(f"{a.out}/labels/{sp}", exist_ok=True)
    n = 0
    for s in range(a.shots):
        gt = sample_shot(rng, ShooterProfile(height=rng.uniform(1.7, 2.05)))
        cam = sample_camera(rng, shooter_pos=gt.shooter_pos)
        frames, g = render_shot(cam, gt, rng, noise_sigma=rng.uniform(1.5, 5))
        W, H = cam.width, cam.height
        split = "val" if rng.random() < a.val_frac else "train"  # split by SHOT (no leakage)
        rim = cam.project(C.rim_points_world(64))
        rim_box = np.r_[rim.min(0), rim.max(0)]
        bb_box_pts = cam.project(C.backboard_points_world()[:4])
        bb_box = np.r_[bb_box_pts.min(0), bb_box_pts.max(0)]
        bb_kps = cam.project(C.backboard_keypoints_world())
        for k in range(0, len(frames), a.every):
            u, d = g["ball_uv"][k], g["ball_diam"][k]
            lines = [yolo_line(0, np.r_[u - d / 2, u + d / 2], W, H), yolo_line(1, rim_box, W, H),
                     yolo_line(2, bb_box, W, H, bb_kps)]
            name = f"s{s:05d}_f{k:04d}"
            cv2.imwrite(f"{a.out}/images/{split}/{name}.jpg", frames[k], [cv2.IMWRITE_JPEG_QUALITY, 90])
            with open(f"{a.out}/labels/{split}/{name}.txt", "w") as fh:
                fh.write("\n".join(x for x in lines if x) + "\n")
            n += 1
    with open(f"{a.out}/dataset.yaml", "w") as fh:
        fh.write(f"path: {os.path.abspath(a.out)}\ntrain: images/train\nval: images/val\n"
                 f"names: {dict(enumerate(CLASSES))}\n# backboard keypoints for YOLO-pose:\nkpt_shape: [8, 3]\n")
    print(f"wrote {n} frames to {a.out}")


if __name__ == "__main__":
    main()
