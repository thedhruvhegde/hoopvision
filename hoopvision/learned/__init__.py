"""Learned components: pretrained / fine-tuned YOLO ball+rim detectors and a pretrained 2-D pose net.

Optional dependency: ``pip install ultralytics`` (pulls torch).  Weight files are not in the
repository except our fine-tune; ``weights.available()`` shows what was found and
results/learned/SOURCES.md says where each came from.  Importing this package does not import
torch; constructing a model does.

API
---
>>> from hoopvision.learned import LearnedDetector, PoseEstimator, analyze_shot_learned, available
>>> available()                       # {"coco": path|None, "basketball": ..., "finetuned": ..., "pose": ...}

Detector (returns ``hoopvision.vision.ball_detector.Detection`` objects, label "ball"/"rim"/"backboard")
    det = LearnedDetector("finetuned")            # or "basketball", "coco" (class 32 'sports ball'), "coco_s", a .pt path
    det(frame_bgr)                                # ball detections (conf >= det.conf), best first
    det.detect_all(frame_bgr, conf=0.01)          # ball + rim (+ backboard) boxes, no motion gate
    pipeline.analyze_shot(frames, fps, detector=det)   # drop-in for the classical detector

Pose (COCO-17 keypoints, same order as hoopvision.pose.kinematics.COCO_KEYPOINTS)
    est = PoseEstimator()                         # YOLOv8n-pose
    people = est(frame_bgr)                       # list[Person(box, keypoints (17,2) NaN=low conf, kp_conf, score)]
    kps, conf, boxes = shooter_keypoints(frames, est, ball_uv)   # (T,17,2): person nearest the ball per frame
    draw_pose(img, kps[k])

End to end
    r = analyze_shot_learned(frames, fps, detector="finetuned", pose="pose", calib=None)
    r.analysis        # pipeline.ShotAnalysis (release_time, entry, p_make, ...)
    r.keypoints, r.pose_coverage, r.release_source ("pose" | "pose-free"), r.kinematics (elbow/knee angles)

Caveats (measured, results/learned/report.md):
* the pose net rarely finds the synthetic renderer's stick figure (median 2 % of frames per view)
  and its keypoints are wrong when it does, so on SYNTHETIC video use pose=None (pose-free release);
  on real video (arena frame, phone video) it finds people reliably and gives plausible releases;
* our fine-tuned detector is trained on synthetic frames only: excellent on synthetic video, many
  false positives on real video -- use "basketball" (third-party, real data) there;
* box diameters carry a few-% size bias that biases the size -> depth cue; pass size_scale
  (results/learned/size_calibration.json) to correct it.
"""
from .weights import available, find_weights, have_torch  # noqa: F401


def __getattr__(name):  # lazy: keep `import hoopvision.learned` free of torch
    if name in ("LearnedDetector", "boxes_to_detections", "best_ball", "motion_gate"):
        from . import detector
        return getattr(detector, name)
    if name in ("PoseEstimator", "Person", "shooter_keypoints", "select_shooter", "draw_pose"):
        from . import pose
        return getattr(pose, name)
    if name in ("analyze_shot_learned", "LearnedShot"):
        from . import analysis
        return getattr(analysis, name)
    raise AttributeError(name)


__all__ = ["available", "find_weights", "have_torch", "LearnedDetector", "PoseEstimator", "Person",
           "shooter_keypoints", "select_shooter", "draw_pose", "analyze_shot_learned", "LearnedShot",
           "boxes_to_detections", "best_ball", "motion_gate"]
