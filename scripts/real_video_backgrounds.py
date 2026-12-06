#!/usr/bin/env python
"""Temporal-median backgrounds of the real clips (input of calibration/analysis scripts).

    python scripts/real_video_backgrounds.py --clips-dir CLIPS --out BG A1 A2 A3 B C

CLIPS/<name>.mp4 are symlinks to the third-party files listed in results/real_video/SOURCES.md:
A1 = chonyy_AI-basketball-analysis/static/uploads/two_score_three_miss.mp4,
A2 = chonyy_basketball-shot-detection/sample/three_score_two_miss.mp4,
A3 = chonyy_AI-basketball-analysis/static/uploads/sample_video.mp4,
B  = chonyy_basketball-shot-detection/sample/raw5.mp4,  C = .../sample/raw3.mp4.
"""
import argparse, os, sys
import cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hoopvision.calib_tools import read_frames  # noqa: E402
from hoopvision.vision.backboard import median_background  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--clips-dir", required=True); ap.add_argument("--out", required=True); ap.add_argument("clips", nargs="+")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
for c in a.clips:
    fr, _ = read_frames(os.path.join(a.clips_dir, f"{c}.mp4"), 60, None)
    cv2.imwrite(os.path.join(a.out, f"bg_{c}.png"), median_background(fr))
