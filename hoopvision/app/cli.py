r"""Command line interface of the personal training tool.

    python -m hoopvision.app analyze VIDEO --db shots.db --player NAME \
        [--calib cam.json] [--focal-prior PX] [--date 2026-11-21T18:00] [--workers 2] \
        [--report session.html] [--save-calib cam.json] [--gt session.gt.json --eval-out eval.json]

    python -m hoopvision.app report --db shots.db --player NAME --out trends.html

``analyze`` segments the video, calibrates once, measures every shot, labels
makes/misses from the video, stores the session in SQLite (re-running replaces
it) and optionally writes the session report.  ``--gt`` (synthetic videos
from ``scripts/make_session_video.py``) also scores the run against ground truth.
``report`` writes the multi-session trend page for one player.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings

from . import store
from .calib_io import save_calibration
from .report import write_session_report, write_trend_report
from .session import MAX_WORKERS, analyze_session


def _cmd_analyze(a) -> int:
    warnings.filterwarnings("ignore")
    from ..pipeline import CalibrationError
    try:
        res = analyze_session(a.video, a.player, calib_json=a.calib, focal_px=a.focal_prior, recorded_at=a.date,
                              workers=min(a.workers, MAX_WORKERS), fps=a.fps)
    except (CalibrationError, RuntimeError) as ex:
        print(f"error: could not calibrate from the backboard ({ex}).\n"
              f"  Try --focal-prior (35 mm-equivalent focal / 36 * width, in px) or --calib cam.json.",
              file=sys.stderr)
        return 2
    con = store.connect(a.db)
    res.session_id = store.save_session(con, res.session, res.shots)
    print(f"[hoopvision] stored session {res.session_id} with {len(res.shots)} shots in {a.db}")
    if a.save_calib:
        save_calibration(a.save_calib, res.calib)
    if a.report:
        write_session_report(a.report, res.session, res.shots)
        print(f"[hoopvision] session report: {a.report}")
    if a.gt:
        from .evaluate import evaluate, format_report, load_gt
        rep = evaluate(res.shots, load_gt(a.gt))
        rep["timings"] = res.timings
        rep["calibration_source"] = res.calib.source
        print(format_report(rep))
        if a.eval_out:
            with open(a.eval_out, "w") as fh:
                json.dump(rep, fh, indent=1, default=float)
    t = res.timings
    print(f"[hoopvision] time: background {t['background_s']:.1f} s, calibration {t['calibration_s']:.1f} s, "
          f"segmentation {t['segmentation_s']:.1f} s, shots {t['analysis_s']:.1f} s "
          f"({t['analysis_per_shot_s']:.1f} s/shot), total {t['total_s']:.1f} s")
    return 0


def _cmd_report(a) -> int:
    con = store.connect(a.db)
    sessions = store.load_sessions(con, a.player)
    if not sessions:
        known = ", ".join(store.players(con)) or "none"
        print(f"error: no sessions for player {a.player!r} in {a.db} (players: {known})", file=sys.stderr)
        return 1
    shots = [store.load_shots(con, s["id"]) for s in sessions]
    write_trend_report(a.out, a.player, sessions, shots)
    print(f"[hoopvision] trend report over {len(sessions)} sessions: {a.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m hoopvision.app", description="hoopvision personal shooting log")
    sub = ap.add_subparsers(dest="cmd", required=True)
    an = sub.add_parser("analyze", help="analyse one session video")
    an.add_argument("video")
    an.add_argument("--db", required=True)
    an.add_argument("--player", required=True)
    an.add_argument("--calib", help="pre-computed calibration JSON (schema in hoopvision/app/calib_io.py)")
    an.add_argument("--focal-prior", type=float, help="focal length prior in pixels (3%% sd)")
    an.add_argument("--date", help="session date-time, ISO 8601 (default: file modification time)")
    an.add_argument("--fps", type=float, help="override the container frame rate")
    an.add_argument("--workers", type=int, default=1, help=f"shot-analysis processes (max {MAX_WORKERS})")
    an.add_argument("--report", help="write the session HTML report here")
    an.add_argument("--save-calib", help="write the session calibration JSON here")
    an.add_argument("--gt", help="ground-truth JSON of a synthetic session (evaluation)")
    an.add_argument("--eval-out", help="write the evaluation JSON here (with --gt)")
    an.set_defaults(func=_cmd_analyze)
    rp = sub.add_parser("report", help="multi-session trend report")
    rp.add_argument("--db", required=True)
    rp.add_argument("--player", required=True)
    rp.add_argument("--out", required=True)
    rp.set_defaults(func=_cmd_report)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    return a.func(a)
