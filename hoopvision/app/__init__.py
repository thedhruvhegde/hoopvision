r"""hoopvision.app: a personal shooting log built on the single-camera pipeline.

A player films a whole practice from a tripod.  The app turns that ONE long
video into per-shot metrics, a session report and trends across sessions:

    video.py      streaming frame access, background from a subsample of frames
    calib_io.py   session calibration (auto, focal prior, or JSON; schema documented there)
    segment.py    shot segmentation: metric ball height from apparent size + ballistic test
    detect.py     faster, output-identical motion-gated ball candidates
    shots.py      per-shot analysis (release without pose, pre-rim prediction, post-hoc entry)
    outcome.py    make/miss from the video (rim-plane geometry + passage through the hoop)
    zones.py      court zones
    coaching.py   consistency statistics and coaching cues (effective-hoop physics)
    store.py      SQLite persistence
    report.py     self-contained HTML session and trend reports
    session.py    end-to-end orchestration
    evaluate.py   scoring against synthetic ground truth
    cli.py        ``python -m hoopvision.app analyze|report``
"""
