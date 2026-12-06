#!/usr/bin/env python3
"""Extract one player's shots from SportVU 7z archives (parallel), validated against the shot chart.

    python scripts/analyze_player_sportvu.py --archives DIR/*.7z --shots shots.csv --player 201142 --out results/durant
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import shutil
import sys
import tempfile
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hoopvision.data.sportvu_shots import event_arrays, find_shots, shot_record  # noqa: E402

SHOTS = {}
PID = 0


def process(archive):
    import py7zr
    tmp = tempfile.mkdtemp()
    out = []
    try:
        with py7zr.SevenZipFile(archive) as z:
            z.extractall(tmp)
        for jf in glob.glob(f"{tmp}/*.json"):
            g = json.load(open(jf))
            gid = str(int(g["gameid"]))
            ev = {int(e["eventId"]): e for e in g["events"]}
            for s in SHOTS.get(gid, []):
                row = {"game_id": gid, "event_id": int(s["GAME_EVENT_ID"]), "date": s["GAME_DATE"],
                       "made": int(s["SHOT_MADE_FLAG"]), "action": s["ACTION_TYPE"], "shot_type": s["SHOT_TYPE"],
                       "zone": s["SHOT_ZONE_BASIC"], "chart_dist_ft": float(s["SHOT_DISTANCE"]),
                       "chart_x_ft": float(s["LOC_X"]) / 10, "chart_y_ft": float(s["LOC_Y"]) / 10, "tracked": False}
                # SportVU event ids are often off by one or two w.r.t. the play-by-play:
                # gather candidate arcs from the neighbouring events too and match on the game clock
                evs = [ev[k] for k in range(row["event_id"] - 2, row["event_id"] + 3) if k in ev]
                target = int(s["PERIOD"]) * 10000 - (60 * int(s["MINUTES_REMAINING"]) + int(s["SECONDS_REMAINING"]))
                if not evs:
                    row["reject_reason"] = "no tracking event"
                    out.append(row)
                    continue
                best, reason = None, "no hand-off->hoop arc"
                for e in evs:
                    arr = event_arrays(e, PID, with_clock=True)
                    if arr is None:
                        continue
                    t, b, sh, clk = arr
                    for cand in find_shots(t, b, sh):
                        dclk = abs(clk[cand[0]] - target)
                        if dclk > 4.0:
                            if reason == "no hand-off->hoop arc":
                                reason = "no arc at the shot-chart time"
                            continue
                        r = shot_record(t, b, sh, shot=cand)
                        if isinstance(r, str):
                            reason = r
                            continue
                        if best is None or dclk < best[0]:
                            best = (dclk, r)
                if best is not None:
                    r = best[1]
                    row.update(r)
                    row["clock_diff_s"] = float(best[0])
                    chart = np.hypot(row["chart_x_ft"], row["chart_y_ft"])
                    row["tracked"] = bool(abs(r["shooter_distance_ft"] - chart) < 3.0)
                    reason = None if row["tracked"] else "shooter not at shot-chart location"
                row["reject_reason"] = reason
                out.append(row)
    except Exception as ex:  # noqa: BLE001
        out.append({"archive": archive, "error": repr(ex)})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def init(shots, pid):
    global SHOTS, PID
    SHOTS, PID = shots, pid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archives", nargs="+", required=True)
    ap.add_argument("--shots", required=True)
    ap.add_argument("--player", type=int, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    shots = {}
    for r in csv.DictReader(open(a.shots)):
        if int(r["PLAYER_ID"]) == a.player:
            shots.setdefault(str(int(r["GAME_ID"])), []).append(r)
    with Pool(a.workers, initializer=init, initargs=(shots, a.player)) as pool:
        rows = [r for part in pool.imap_unordered(process, a.archives) for r in part]
    json.dump(rows, open(f"{a.out}/shots.json", "w"), indent=1)
    ok = [r for r in rows if r.get("tracked")]
    print(f"{len(rows)} shot-chart attempts in these games, {len(ok)} tracked & validated, "
          f"{sum('error' in r for r in rows)} archive errors")


if __name__ == "__main__":
    main()
