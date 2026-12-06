#!/usr/bin/env python3
"""Fine-tune a COCO-pretrained YOLO detector on {ball, rim, backboard} (Great Lakes).

    pip install ultralytics
    python scripts/train_detector.py --data data/yolo_synth/dataset.yaml --model yolov8s.pt --imgsz 1280

Notes for small objects (a ball is often 10-30 px):
  * train at imgsz 1280 so the P3/8 feature-pyramid level sees the ball at >= 2-4 cells;
  * keep mosaic augmentation but disable large scale-down (scale=0.3);
  * add motion-blur augmentation (Albumentations MotionBlur) -- blur removes high
    spatial frequencies exactly as in fast real shots;
  * evaluate AP@0.5 AND centre-distance AP (vision/boxes.py), since IoU is harsh
    for tiny boxes: a 4 px shift of a 20 px box already gives IoU 0.67.

Slurm sketch (one GPU):
    #SBATCH --partition=gpu --gpus=1 --cpus-per-task=8 --mem=32G --time=06:00:00
    module load python cuda
    python scripts/train_detector.py --data ... --epochs 80
"""
import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolov8s.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--pose", action="store_true", help="train the backboard keypoint head (yolov8s-pose.pt)")
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO("yolov8s-pose.pt" if a.pose else a.model)
    model.train(data=a.data, imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, scale=0.3, mosaic=1.0,
                close_mosaic=10, patience=20, cos_lr=True, project="runs/hoopvision")
    print(model.val())


if __name__ == "__main__":
    main()
