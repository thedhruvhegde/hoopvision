#!/usr/bin/env python3
"""Checks of the learned components and of our geometry on REAL images (no synthetic data).

    python scripts/learned_real_checks.py --out results/learned

1. DeepSportradar / Keemotion arena frame with its provided calibration (the only DeepSportradar
   image + calibration we could obtain: a test fixture of gitlab.com/deepsport/deepsport_utilities,
   game 94132 frame 0, 1920x1080):
   a. our calibration vs theirs: (i) classical backboard detector -> calibrate_from_backboard;
      (ii) oracle backboard keypoints (projected with THEIR camera, + noise) -> calibrate_from_backboard,
      i.e. our solver at broadcast geometry; (iii) floor landmarks measured in the image (white-line
      intersections, RANSAC/TLS) -> plane homography -> focal from the IAC -> PnP + LM.
   b. ball size -> depth Z = f D / d (learned box short side, tiled 2x inference) with their camera:
      3-D plausibility (height above floor; the held ball vs the holder's feet from the pose net).
   c. pose network skeletons on the frame (qualitative).
2. avishah3 test video (outdoor phone video, 960x540): detection rates, a pose-based release on a
   real shot (qualitative: no ground truth exists), overlay figures.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hoopvision import constants as C  # noqa: E402
from hoopvision.geometry.calibration import (calibrate_from_backboard, decompose_projection,  # noqa: E402
                                             focal_from_homography, pnp_known_K)
from hoopvision.geometry.camera import Camera  # noqa: E402
from hoopvision.geometry.homography import dlt_homography  # noqa: E402
from hoopvision.vision.backboard import detect_backboard, ransac_line  # noqa: E402
from hoopvision.vision.boxes import nms  # noqa: E402

SRC = os.environ.get("HOOPVISION_LEARNED_SRC", "data/learned_src")
DSR_IMG = f"{SRC}/gitlab_deepsport_utilities/tests/input_imgs/game_94132_frame_idx_0.png"
VIDEO = f"{SRC}/avishah3/video_test_5.mp4"

# Keemotion calibration of that frame, copied from deepsport_utilities/tests/test_calib.py (units: cm,
# world origin = far-left court corner, x along the court, y across, z DOWN).
K_DSR = np.array([[1.24710165e+03, -3.09307822e-07, -9.59999971e+02], [0, -1.24710170e+03, -5.40000005e+02],
                  [0, 0, -9.99999971e-01]])
R_DSR = np.array([[9.98153533e-01, -6.07414639e-02, -4.16965239e-11], [-2.15711992e-02, -3.54475630e-01, -9.34816405e-01],
                  [5.67821169e-02, 9.33090297e-01, -3.55131368e-01]])
T_DSR = np.array([-1265.43374602, 305.21811614, -2383.12629084])
FIBA = dict(L=2800.0, W=1500.0, key_w=490.0, key_l=575.0, circle_r=180.0, rim_off=160.0)
DSR_BALL_D = 0.238  # m (deepsport_utilities.court.BALL_DIAMETER = 23.8 cm)

# Keemotion (cm, z down)  ->  hoopvision world (m): origin below the LEFT rim, +y into the court, +z up
M = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], float) / 100.0
OFF = np.array([-FIBA["W"] / 2 / 100, -FIBA["rim_off"] / 100, 0.0])


def k2w(Xk):
    return np.asarray(Xk, float) @ M.T + OFF


def dsr_camera() -> Camera:
    """Their camera expressed in OUR world frame as a hoopvision Camera."""
    P_k = K_DSR @ np.c_[R_DSR, T_DSR]
    # X_k = M^-1 (X_w - OFF)  ->  P_w = P_k [M^-1 | -M^-1 OFF]
    Mi = np.linalg.inv(M)
    P_w = P_k @ np.r_[np.c_[Mi, -Mi @ OFF], [[0, 0, 0, 1]]]
    K, R, t = decompose_projection(P_w)
    return Camera(K, R, t, 1920, 1080)


def cam_summary(cam: Camera) -> dict:
    c = cam.center
    return {"f_px": float(cam.f), "center_m": c.round(3).tolist(), "height_m": float(c[2]),
            "dist_to_rim_m": float(np.linalg.norm(c - C.RIM_CENTER))}


def cam_compare(cam: Camera, ref: Camera) -> dict:
    ang = np.degrees(np.arccos(np.clip((np.trace(cam.R @ ref.R.T) - 1) / 2, -1, 1)))
    return {"f_err_pct": float(100 * (cam.f / ref.f - 1)), "center_err_m": float(np.linalg.norm(cam.center - ref.center)),
            "rot_err_deg": float(ang)}


# ------------------------------------------------------------ floor lines
def court_lines_k():
    """Straight WHITE court lines (Keemotion cm): name -> (start, end) on the floor."""
    L, W = FIBA["L"], FIBA["W"]
    return {"near sideline": ((0, W), (L, W)), "far sideline": ((0, 0), (L, 0)), "halfway line": ((L / 2, 0), (L / 2, W)),
            "left baseline": ((0, 0), (0, W)), "right baseline": ((L, 0), (L, W))}


def whiteness(bgr):
    """Thin-bright-line response: white top-hat of the HSV value channel (lines are only ~4-8 px
    wide; the camera renders them bluish, so a saturation test is unreliable)."""
    v = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 2]
    th = cv2.morphologyEx(v, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    return cv2.GaussianBlur(th.astype(float), (0, 0), 1.0)


def fit_image_line(wmap, uv_samples, search=12, min_peak=20.0, rng=None):
    """Search along the normal of a predicted line for the white ridge; RANSAC + TLS line fit.
    The prediction only places the search band; the fitted line comes from the image."""
    H, W = wmap.shape
    d = uv_samples[-1] - uv_samples[0]
    n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    offs = np.arange(-search, search + 1)
    pts = []
    for p in uv_samples:
        q = p[None] + offs[:, None] * n[None]
        ok = (q[:, 0] >= 0) & (q[:, 0] < W - 1) & (q[:, 1] >= 0) & (q[:, 1] < 975)  # above the score overlay
        if ok.sum() < len(offs):
            continue
        v = wmap[np.round(q[:, 1]).astype(int), np.round(q[:, 0]).astype(int)]
        i = int(np.argmax(v))
        if v[i] > min_peak and 0 < i < len(offs) - 1:
            a, b, c = v[i - 1], v[i], v[i + 1]
            sub = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
            pts.append(q[i] + sub * n)
    pts = np.array(pts)
    if len(pts) < 10:
        return None, len(pts), 0
    l = ransac_line(pts, thr=1.5, rng=rng or np.random.default_rng(0))
    if l is None:
        return None, len(pts), 0
    inl = int((np.abs(pts @ l[:2] + l[2]) < 1.5).sum())
    return l, len(pts), inl


def calibrate_from_floor(img_pts, floor_xy_m, size):
    """Floor plane homography -> f from the image of the absolute conic -> PnP (known K) + LM."""
    W, Hh = size
    H = dlt_homography(floor_xy_m, img_pts)
    f = focal_from_homography(H, W / 2, Hh / 2)
    if f is None:
        return None, None
    K = Camera.intrinsics(f, W / 2, Hh / 2)
    Xw = np.c_[floor_xy_m, np.zeros(len(floor_xy_m))]
    cam = pnp_known_K(Xw, img_pts, K, W, Hh)
    return cam, f


# ------------------------------------------------------------ tiled detection
def tiled_detect(det, bgr, zoom=2.0, tile=640, conf=0.05):
    """SAHI-style: upsample x zoom, run the detector on overlapping tiles, map back, NMS."""
    big = cv2.resize(bgr, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    H, W = big.shape[:2]
    step = int(tile * 0.75)
    boxes, scores, labels = [], [], []
    for y in range(0, max(H - tile, 0) + step, step):
        for x in range(0, max(W - tile, 0) + step, step):
            crop = big[y:y + tile, x:x + tile]
            for d in det.detect_all(np.ascontiguousarray(crop), conf=conf):
                boxes.append((d.box + [x, y, x, y]) / zoom)
                scores.append(d.score)
                labels.append(d.label)
    if not boxes:
        return []
    from hoopvision.learned.detector import boxes_to_detections
    B, S, Lb = np.array(boxes), np.array(scores), np.array(labels)
    out = []
    for lab in set(labels):
        i = np.flatnonzero(Lb == lab)
        k = i[nms(B[i], S[i], 0.4)]
        out += boxes_to_detections(B[k], S[k], [lab] * len(k))
    return sorted(out, key=lambda d: -d.score)


def ray_floor(cam: Camera, uv):
    r = cam.rays(np.atleast_2d(uv))[0]
    c = cam.center
    s = -c[2] / r[2]
    return c + s * r


# ------------------------------------------------------------ DeepSportradar frame
def dsr_checks(out, figs):
    from hoopvision.learned import LearnedDetector, PoseEstimator, available, draw_pose
    img = cv2.imread(DSR_IMG)
    res = {"image": "deepsport_utilities tests/input_imgs/game_94132_frame_idx_0.png (1920x1080)"}
    ref = dsr_camera()
    res["provided_camera"] = cam_summary(ref)
    # sanity: the provided camera, converted, projects the left rim where theirs does
    P_k = K_DSR @ np.c_[R_DSR, T_DSR]
    xk = P_k @ np.r_[FIBA["rim_off"], FIBA["W"] / 2, -305.0, 1]
    res["frame_conversion_check_px"] = float(np.linalg.norm(ref.project(C.RIM_CENTER[None])[0] - xk[:2] / xk[2]))
    W, H = 1920, 1080
    # (i) classical backboard detector
    try:
        kp = detect_backboard(img)
        cal = calibrate_from_backboard(kp, (W, H))
        res["calib_classical_backboard"] = {**cam_compare(cal.camera, ref), "plausible": bool(cal.plausible),
                                            "reproj_rmse_px": float(cal.reproj_rmse),
                                            "keypoint_err_px_vs_provided": float(np.median(np.linalg.norm(
                                                kp - ref.project(C.backboard_keypoints_world()), axis=1)))}
    except Exception as ex:  # noqa: BLE001 - report whatever failed
        res["calib_classical_backboard"] = {"error": repr(ex)}
    kp_or = ref.project(C.backboard_keypoints_world())
    res["board_keypoints_projected_px"] = kp_or.round(1).tolist()
    # (ii) oracle board keypoints + noise
    rows = []
    for sig in (0.0, 0.5, 1.0, 2.0):
        errs = []
        for rep in range(20 if sig > 0 else 1):
            rng = np.random.default_rng(rep)
            try:
                cal = calibrate_from_backboard(kp_or + rng.normal(0, sig, kp_or.shape), (W, H))
                errs.append(cam_compare(cal.camera, ref))
            except Exception:  # noqa: BLE001
                pass
        if errs:
            rows.append({"sigma_px": sig, "n": len(errs), "abs_f_err_pct_med": float(np.median([abs(e["f_err_pct"]) for e in errs])),
                         "center_err_m_med": float(np.median([e["center_err_m"] for e in errs])),
                         "rot_err_deg_med": float(np.median([e["rot_err_deg"] for e in errs]))})
    res["calib_oracle_board_keypoints"] = rows
    # (iii) straight white court lines measured in the image -> intersections -> floor homography
    wmap = whiteness(img)
    fitted, line_info = {}, {}
    for nm, (A, B) in court_lines_k().items():
        t = np.linspace(0, 1, 400)
        Pk = np.c_[A[0] + t * (B[0] - A[0]), A[1] + t * (B[1] - A[1]), 0 * t]
        uv = ref.project(k2w(Pk))
        inside = (uv[:, 0] > 5) & (uv[:, 0] < W - 5) & (uv[:, 1] > 5) & (uv[:, 1] < 975)
        if inside.sum() < 20:
            line_info[nm] = "not visible"
            continue
        l, n_pts, n_inl = fit_image_line(wmap, uv[inside][::4])
        if l is None or n_inl < 15:
            line_info[nm] = f"not found ({n_pts} ridge points)"
            continue
        dpred = np.abs(uv[inside] @ l[:2] + l[2])
        fitted[nm] = (l, A, B)
        line_info[nm] = {"ridge_points": n_pts, "inliers": n_inl,
                         "provided_calib_to_measured_line_px": {"median": round(float(np.median(dpred)), 2), "max": round(float(dpred.max()), 2)}}
    res["court_lines"] = line_info
    img_pts, floor, names = [], [], []
    cross = [("near sideline", "halfway line"), ("far sideline", "halfway line"), ("near sideline", "left baseline"),
             ("far sideline", "left baseline"), ("near sideline", "right baseline"), ("far sideline", "right baseline")]
    for a_, b_ in cross:
        if a_ in fitted and b_ in fitted:
            x = np.cross(fitted[a_][0], fitted[b_][0])
            if abs(x[2]) < 1e-9:
                continue
            # world intersection of the two court lines (axis-aligned: one has constant y, the other constant x)
            yk = fitted[a_][1][1]
            xk = fitted[b_][1][0]
            img_pts.append(x[:2] / x[2])
            floor.append(k2w([[xk, yk, 0]])[0][:2])
            names.append(f"{a_} x {b_}")
    res["floor_points"] = {"n": len(names), "names": names, "img": np.array(img_pts).round(1).tolist()}
    if len(names) >= 4:
        cam, f = calibrate_from_floor(np.array(img_pts), np.array(floor), (W, H))
        if cam is not None:
            e = np.linalg.norm(cam.project(np.c_[np.array(floor), np.zeros(len(floor))]) - np.array(img_pts), axis=1)
            res["calib_floor_lines"] = {**cam_compare(cam, ref), "f_iac_px": float(f), "reproj_rmse_px": float(np.sqrt(np.mean(e ** 2))),
                                        "camera": cam_summary(cam)}
            # sensitivity: perturb the measured image points by 1 px (20 draws)
            sens = []
            for rep in range(20):
                rng = np.random.default_rng(rep)
                c2, _ = calibrate_from_floor(np.array(img_pts) + rng.normal(0, 1.0, (len(img_pts), 2)), np.array(floor), (W, H))
                if c2 is not None:
                    sens.append(abs(cam_compare(c2, ref)["f_err_pct"]))
            res["calib_floor_lines"]["abs_f_err_pct_with_1px_noise_median"] = float(np.median(sens)) if sens else None
    # (b) ball size -> depth with THEIR camera (full-frame + tiled 2x inference, merged by NMS)
    av = available()
    balls = []
    for name in ("basketball", "coco", "finetuned"):
        if av.get(name) is None:
            continue
        det = LearnedDetector(name, conf=0.05, labels=("ball",))
        thr = 0.2 if name != "coco" else 0.1
        cand = [d for d in det.detect_all(img, conf=thr) if d.label == "ball"] + \
            [d for d in tiled_detect(det, img, zoom=2.0, conf=thr) if d.label == "ball"]
        if cand:
            Bx = np.array([d.box for d in cand]); Sc = np.array([d.score for d in cand])
            cand = [cand[i] for i in nms(Bx, Sc, 0.3)]
        for d in cand:
            if d.label != "ball" or d.diameter < 5:
                continue
            Z = ref.f * DSR_BALL_D / d.diameter
            X = ref.backproject_depth(d.center[None], np.array([Z]))[0]
            balls.append({"model": name, "uv": d.center.round(1).tolist(), "d_px": round(d.diameter, 1), "score": round(d.score, 2),
                          "depth_m": round(float(Z), 2), "height_m": round(float(X[2]), 2),
                          "dist_to_left_rim_m": round(float(np.linalg.norm(X - C.RIM_CENTER)), 2)})
    # people / feet (pose) -> the held ball vs the holder's feet
    est = PoseEstimator()
    people = est(img)
    res["pose_people_detected"] = len(people)
    feet = []
    for p in people:
        ank = p.keypoints[[15, 16]]
        if np.isfinite(ank).all():
            feet.append((p, ray_floor(ref, ank.mean(0)[None])))
    for b in balls:
        uv = np.array(b["uv"])
        hold = [(p, F) for p, F in feet if p.box[0] - 10 <= uv[0] <= p.box[2] + 10 and p.box[1] <= uv[1] <= p.box[3]]
        if hold:
            p, F = hold[0]
            Z = ref.f * DSR_BALL_D / b["d_px"]
            X = ref.backproject_depth(uv[None], np.array([Z]))[0]
            b["held_by_person"] = True
            b["horizontal_dist_to_holder_feet_m"] = round(float(np.linalg.norm(X[:2] - F[:2])), 2)
            # the same ball if it were at the holder's depth (ray through the ball at the holder's foot distance)
            r = ref.rays(uv[None])[0]
            Zfeet = float((ref.R @ (F - ref.center))[2])
            b["depth_if_at_holder_m"] = round(Zfeet, 2)
            b["implied_d_px_at_holder"] = round(float(ref.f * DSR_BALL_D / Zfeet), 1)
            _ = r
    res["balls"] = balls
    # figures
    vis = img.copy()
    for p in people:
        vis = draw_pose(vis, p.keypoints, (0, 255, 0), 2)
    for b in balls:
        c = tuple(np.round(b["uv"]).astype(int))
        cv2.circle(vis, c, int(b["d_px"] / 2 + 3), (0, 255, 255), 2)
        cv2.putText(vis, f"{b['model'][:4]} d={b['d_px']} h={b['height_m']}m", (c[0] + 12, c[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    for (u, v) in kp_or:
        cv2.drawMarker(vis, (int(round(u)), int(round(v))), (255, 0, 255), cv2.MARKER_CROSS, 8, 1)
    for nm, (l, _, _) in fitted.items():
        xs = np.array([0, W])
        if abs(l[1]) > 1e-6:
            ys = -(l[0] * xs + l[2]) / l[1]
            cv2.line(vis, (0, int(ys[0])), (W, int(ys[1])), (255, 255, 0), 1, cv2.LINE_AA)
        else:
            cv2.line(vis, (int(-l[2] / l[0]), 0), (int(-l[2] / l[0]), H), (255, 255, 0), 1, cv2.LINE_AA)
    for p in img_pts:
        cv2.drawMarker(vis, tuple(np.round(p).astype(int)), (255, 255, 0), cv2.MARKER_TILTED_CROSS, 14, 2)
    cv2.imwrite(f"{figs}/dsr_pose_balls_landmarks.jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return res


# ------------------------------------------------------------ real phone video
def head_box(kp):
    """Box around the face keypoints (nose, eyes, ears), padded; None if not visible."""
    h = kp[:5][np.isfinite(kp[:5, 0])]
    if len(h) < 2:
        return None
    sh = kp[[5, 6]]
    s = np.linalg.norm(sh[0] - sh[1]) if np.isfinite(sh).all() else 20.0
    pad = max(0.6 * s, 8.0)
    return np.r_[h.min(0) - pad, h.max(0) + pad]


def video_checks(out, figs, step=10):
    from hoopvision.learned import LearnedDetector, PoseEstimator, available, draw_pose
    from hoopvision.learned.pose import select_shooter
    from hoopvision.pose.kinematics import KP, detect_release, shooting_side, shot_kinematics
    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    av = available()
    dets = {m: LearnedDetector(m, conf=0.25 if m != "coco" else 0.1, labels=("ball", "rim"), motion_gate=False)
            for m in ("basketball", "coco", "finetuned") if av.get(m)}
    est = PoseEstimator()
    stats = {m: {"ball": 0, "rim": 0} for m in dets}
    n_pose, n_s = 0, 0
    sample_imgs = []
    raised = []
    for k in range(0, n, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, f = cap.read()
        if not ok:
            break
        n_s += 1
        per = {}
        for m, d in dets.items():
            dd = d.detect_all(f)
            per[m] = dd
            stats[m]["ball"] += any(x.label == "ball" for x in dd)
            stats[m]["rim"] += any(x.label == "rim" for x in dd)
        people = est(f)
        n_pose += bool(people)
        if len(sample_imgs) < 4 and k % 600 == 300:
            sample_imgs.append((k, f, per, people))
        for p in people:
            kp = p.keypoints
            if np.isfinite(kp[[0, 9, 10], 1]).all() and kp[9, 1] < kp[0, 1] and kp[10, 1] < kp[0, 1]:
                raised.append((k, people))
                break
    res = {"video": "avishah3/video_test_5.mp4", "fps": fps, "frames": n, "sampled_every": step, "n_sampled": n_s,
           "ball_frame_rate": {m: stats[m]["ball"] / n_s for m in dets}, "rim_frame_rate": {m: stats[m]["rim"] / n_s for m in dets},
           "pose_any_person_rate": n_pose / n_s}
    cols = {"basketball": (0, 220, 0), "coco": (0, 200, 255), "finetuned": (255, 0, 255)}
    tiles = []
    for k, f, per, people in sample_imgs:
        v = f.copy()
        for p in people:
            v = draw_pose(v, p.keypoints, (255, 255, 0), 2)
        for m, dd in per.items():
            for x in dd[:4]:
                cv2.rectangle(v, tuple(np.round(x.box[:2]).astype(int)), tuple(np.round(x.box[2:]).astype(int)), cols[m], 2)
                cv2.putText(v, f"{m}:{x.label} {x.score:.2f}", tuple(np.round(x.box[:2]).astype(int) - [0, 4]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, cols[m], 1, cv2.LINE_AA)
        cv2.putText(v, f"frame {k}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        tiles.append(cv2.resize(v, (640, 360)))
    if tiles:
        while len(tiles) % 2:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
        cv2.imwrite(f"{figs}/video_detections_pose.jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
    # --- real shots: arms-up events from the pose net (both wrists above the nose) -> full-rate windows
    events = []
    for k, ppl in raised:
        if not events or k - events[-1] > 3 * fps:
            events.append(k)
    shots = []
    for ev_i, k_ev in enumerate(events[:4]):
        k0 = max(k_ev - int(1.5 * fps), 0)
        k1 = min(k_ev + int(1.0 * fps), n)
        cap.set(cv2.CAP_PROP_POS_FRAMES, k0)
        frames = []
        for _ in range(k1 - k0):
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        T = len(frames)
        uv, dia = np.full((T, 2), np.nan), np.full(T, np.nan)
        kps = np.full((T, 17, 2), np.nan)
        prev = None
        for i, f in enumerate(frames):
            people = est(f)
            heads = [head_box(p.keypoints) for p in people]
            for m in ("basketball", "coco"):  # (our synthetic fine-tune fires on real clutter, see report)
                if m not in dets:
                    continue
                bb = [x for x in dets[m].detect_all(f, conf=0.1) if x.label == "ball"
                      and not any(h is not None and h[0] <= x.center[0] <= h[2] and h[1] <= x.center[1] <= h[3] for h in heads)]
                if bb:
                    uv[i], dia[i] = bb[0].center, bb[0].diameter
                    break
            p = select_shooter(people, uv[i] if np.isfinite(uv[i, 0]) else None, prev)
            if p is not None:
                kps[i], prev = p.keypoints, p.box
        t = np.arange(T) / fps
        d_fill = np.where(np.isfinite(dia), dia, np.nanmedian(dia) if np.isfinite(dia).any() else 20.0)
        rel = detect_release(kps, uv, d_fill, t)
        dist = np.minimum(np.linalg.norm(uv - kps[:, KP["l_wrist"]], axis=1), np.linalg.norm(uv - kps[:, KP["r_wrist"]], axis=1))
        shot = {"event_frame": int(k_ev), "window": [int(k0), int(k0 + T)], "ball_found_frac": round(float(np.mean(np.isfinite(uv[:, 0]))), 3),
                "shooter_found_frac": round(float(np.mean(np.isfinite(kps[:, 5, 0]) | np.isfinite(kps[:, 6, 0]))), 3),
                "release_frame": round(k0 + float(rel) * fps, 1) if np.isfinite(rel) else None}
        if np.isfinite(rel):
            side = shooting_side(kps, uv)
            try:
                kin = shot_kinematics(kps, t, rel, side)
                shot.update({"side": side, **{kk: round(v, 2) for kk, v in kin.items()}})
            except ValueError:
                pass
            i = int(np.clip(round(rel * fps), 0, T - 1))
            tiles = []
            for j in (i - 4, i, i + 4):
                j = int(np.clip(j, 0, T - 1))
                v = draw_pose(frames[j], kps[j], (0, 255, 0), 2)
                if np.isfinite(uv[j]).all():
                    cv2.circle(v, tuple(np.round(uv[j]).astype(int)), int(d_fill[j] / 2) + 3, (0, 165, 255), 2)
                cv2.putText(v, f"frame {k0 + j}" + ("  <- detected release" if j == i else ""), (10, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                tiles.append(cv2.resize(v, (480, 270)))
            cv2.imwrite(f"{figs}/video_release_shot{ev_i}.jpg", np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 3.2))
        ax.plot(k0 + np.arange(T), dist, ".-", label="ball - nearer wrist (px)")
        ax.plot(k0 + np.arange(T), d_fill, "--", label="ball diameter (px) = threshold")
        if np.isfinite(rel):
            ax.axvline(k0 + rel * fps, color="k", lw=1, label="detected release")
        ax.set_xlabel("video frame"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
        ax.set_title("real video: wrist-ball hand-off (YOLOv8n-pose + basketball detector)", fontsize=9)
        fig.tight_layout(); fig.savefig(f"{figs}/video_release_curve_shot{ev_i}.png", dpi=130); plt.close(fig)
        shots.append(shot)
    res["arms_up_events"] = len(events)
    res["shots"] = shots
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/learned")
    ap.add_argument("--skip-video", action="store_true")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(2)
    figs = f"{a.out}/figures"
    os.makedirs(figs, exist_ok=True)
    res = {"deepsportradar": dsr_checks(a.out, figs) if os.path.exists(DSR_IMG) else "image not found"}
    if not a.skip_video and os.path.exists(VIDEO):
        res["video"] = video_checks(a.out, figs)
    with open(f"{a.out}/real_checks.json", "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
