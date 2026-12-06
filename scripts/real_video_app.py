#!/usr/bin/env python
"""Run the session app (python -m hoopvision.app analyze) on a real clip with the tuned detector.

    python scripts/real_video_app.py VIDEO --calib CALIB.json --db shots.db [--report r.html] [--json out.json]
"""
import argparse, json, os, sys, warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hoopvision.realvideo.detector import install_app_detector  # noqa: E402


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("--calib", required=True); ap.add_argument("--db", required=True)
    ap.add_argument("--player", default="third-party"); ap.add_argument("--report"); ap.add_argument("--json")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--fps", type=float, help="override the container frame rate (re-timed clips)")
    a = ap.parse_args()
    install_app_detector()
    from hoopvision.app import store
    from hoopvision.app.session import analyze_session
    res = analyze_session(a.video, a.player, calib_json=a.calib, workers=min(a.workers, 2), fps=a.fps)
    con = store.connect(a.db)
    store.save_session(con, res.session, res.shots)
    if a.report:
        from hoopvision.app.report import write_session_report
        write_session_report(a.report, res.session, res.shots)
    rows = [s.as_row() | {"details": s.details} for s in res.shots]
    for s in res.shots:
        print(f"shot {s.shot_index}: frames {s.start_frame}-{s.stop_frame} ok={s.ok} {s.error} "
              f"rel_h={s.release_height:.2f} v={s.release_speed:.2f} ang={s.release_angle:.1f} "
              f"entry={s.entry_angle:.1f} p={s.p_make:.2f} out={s.outcome}({s.outcome_method}) rmse={s.reproj_rmse:.2f}")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump({"fps": res.info.fps, "windows": [w.__dict__ for w in res.windows], "shots": rows}, fh, indent=1,
                  default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))


if __name__ == "__main__":
    main()
