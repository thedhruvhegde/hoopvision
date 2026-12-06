#!/usr/bin/env python3
"""Fine-tune a COCO-pretrained YOLOv8 detector on the synthetic {ball, rim, backboard} export (CPU).

    python scripts/export_yolo_dataset.py --shots 60 --every 3 --seed 11 --out data/learned_data/yolo_synth
    python scripts/learned_train.py --src data/learned_data/yolo_synth \
        --model data/learned_src/weights_official/yolov8n.pt --imgsz 960 --epochs 4 \
        --out results/learned/weights/finetuned_yolov8n.pt

The export writes YOLO-pose rows for the backboard (box + 8 keypoints).  For the
*detection* task those extra columns would be parsed as a polygon, so this script
builds a detection copy of the dataset (images symlinked, labels cut to
"cls cx cy w h").  Training uses at most 2 CPU threads / 2 dataloader workers.
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import time


def make_det_dataset(src: str, dst: str) -> str:
    for sp in ("train", "val"):
        os.makedirs(f"{dst}/images/{sp}", exist_ok=True)
        os.makedirs(f"{dst}/labels/{sp}", exist_ok=True)
        for im in glob.glob(f"{src}/images/{sp}/*.jpg"):
            d = f"{dst}/images/{sp}/{os.path.basename(im)}"
            if not os.path.exists(d):
                os.symlink(os.path.abspath(im), d)
        for lb in glob.glob(f"{src}/labels/{sp}/*.txt"):
            with open(lb) as fh:
                rows = [" ".join(r.split()[:5]) for r in fh.read().splitlines() if r.strip()]
            with open(f"{dst}/labels/{sp}/{os.path.basename(lb)}", "w") as fh:
                fh.write("\n".join(rows) + "\n")
    y = f"{dst}/dataset.yaml"
    with open(y, "w") as fh:
        fh.write(f"path: {os.path.abspath(dst)}\ntrain: images/train\nval: images/val\n"
                 "names: {0: ball, 1: rim, 2: backboard}\n")
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--model", required=True, help="COCO-pretrained YOLOv8 .pt")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--project", default="data/learned_data/runs")
    ap.add_argument("--name", default="ft_yolov8n")
    ap.add_argument("--out", default="results/learned/weights/finetuned_yolov8n.pt")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(2)
    from ultralytics import YOLO
    y = make_det_dataset(a.src, a.src.rstrip("/") + "_det")
    t0 = time.time()
    model = YOLO(a.model)
    model.train(data=y, imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, workers=2, device="cpu",
                scale=0.3, mosaic=1.0, close_mosaic=1, cos_lr=True, warmup_epochs=1, fraction=a.fraction, amp=False,
                plots=True, project=a.project, name=a.name, exist_ok=True, patience=50, verbose=False)
    best = os.path.join(a.project, a.name, "weights", "best.pt")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    shutil.copy(best, a.out)
    print(f"training took {time.time() - t0:.0f} s; copied {best} -> {a.out}")


if __name__ == "__main__":
    main()
