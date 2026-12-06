r"""League-scale shot extraction: every game archive is decompressed and parsed ONCE,
and every official shot-chart attempt in it (all shooters) is matched to a tracked arc.

Matching (identical to ``scripts/analyze_player_sportvu.py``, validated on Kevin Durant):
  * SportVU event ids are often off by one or two w.r.t. the play-by-play, so candidate
    arcs are gathered from events  GAME_EVENT_ID - 2 .. GAME_EVENT_ID + 2 ;
  * a candidate is a shooter hand-off -> hoop arrival (``sportvu_shots.find_shots``) whose
    hand-off game clock is within 4 s of the chart clock (chart clock has 1 s resolution);
    the closest-in-clock candidate that passes ``shot_record`` quality checks wins;
  * the shot is *validated* (``tracked = True``) if the tracked shooter's distance to the hoop
    agrees with the chart distance within 3 ft.

Efficiency: each event is parsed once into (t, ball, {player: xy}, clock) by
``sportvu_shots.event_arrays_all`` and cached for the game, so a game with ~170 attempts costs
one JSON load (~3 s) plus ~60 ms per tracked shot for the drag-ODE refit
(``sportvu_shots.drag_refit_fast``, numerically identical to ``drag_refit``).

Output per attempt: chart fields (game, date, player, team, made, location, shot type),
the parabola-fit arc features, and the drag-refit rim-plane quantities, which are the
primary depth / lateral / entry-angle measurements (the parabola biases depth by ~+0.2 ft
and entry angle by ~-1.5 deg).  Raw arcs are written to a separate gzip JSON-lines file so
that the fits can be redone without re-downloading the tracking data.
"""
from __future__ import annotations

import csv
import glob
import gzip
import json
import os
import shutil
import tempfile

import numpy as np

from ..data.sportvu_shots import drag_refit_fast, event_arrays_all, find_shots, shot_record

CHART_FIELDS = ["GAME_ID", "GAME_EVENT_ID", "PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "TEAM_NAME", "PERIOD",
                "MINUTES_REMAINING", "SECONDS_REMAINING", "ACTION_TYPE", "SHOT_TYPE", "SHOT_ZONE_BASIC",
                "SHOT_DISTANCE", "LOC_X", "LOC_Y", "SHOT_MADE_FLAG", "GAME_DATE", "HTM", "VTM"]

ARC_KEYS = ("arc_t", "arc_xyz", "hoop", "i0")
FEATURE_KEYS = ["n_frames", "fit_rmse_ft", "flight_s", "obs_to_rim_s", "release_height_ft", "release_speed_fts",
                "release_angle_deg", "release_x_ft", "release_y_ft", "apex_ft", "entry_angle_deg", "entry_speed_fts",
                "depth_err_ft", "lateral_err_ft", "entry_offset_ft", "entry_sd_ft", "tv_distance_ft",
                "shooter_distance_ft"]


def load_chart(path: str, min_dist: float = 8.0) -> dict[str, list[dict]]:
    """{game_id (no leading zeros): [chart rows with SHOT_DISTANCE >= min_dist]}."""
    out: dict[str, list[dict]] = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if float(r["SHOT_DISTANCE"]) < min_dist:
                continue
            out.setdefault(str(int(r["GAME_ID"])), []).append({k: r[k] for k in CHART_FIELDS})
    return out


def chart_row(s: dict) -> dict:
    return {"game_id": str(int(s["GAME_ID"])), "event_id": int(s["GAME_EVENT_ID"]), "date": s["GAME_DATE"],
            "player_id": int(s["PLAYER_ID"]), "player": s["PLAYER_NAME"], "team_id": int(s["TEAM_ID"]),
            "team": s["TEAM_NAME"], "home": s["HTM"], "away": s["VTM"], "period": int(s["PERIOD"]),
            "made": int(s["SHOT_MADE_FLAG"]), "action": s["ACTION_TYPE"], "shot_type": s["SHOT_TYPE"],
            "is3": int(s["SHOT_TYPE"].startswith("3")), "zone": s["SHOT_ZONE_BASIC"],
            "chart_dist_ft": float(s["SHOT_DISTANCE"]), "chart_x_ft": float(s["LOC_X"]) / 10,
            "chart_y_ft": float(s["LOC_Y"]) / 10, "tracked": False}


class GameEvents:
    """Lazily parsed, cached events of one game (each event parsed at most once)."""

    def __init__(self, game: dict):
        self.raw = {int(e["eventId"]): e for e in game["events"]}
        self.cache: dict[int, object] = {}

    def get(self, eid: int):
        if eid not in self.raw:
            return None
        if eid not in self.cache:
            self.cache[eid] = event_arrays_all(self.raw[eid])
        return self.cache[eid]

    def __contains__(self, eid):
        return eid in self.raw


def match_shot(events: GameEvents, s: dict, max_dclk: float = 4.0, loc_tol: float = 3.0, drag: bool = True):
    """Match one shot-chart attempt to a tracked arc.  Returns (row, arc or None)."""
    row = chart_row(s)
    pid = row["player_id"]
    eids = [k for k in range(row["event_id"] - 2, row["event_id"] + 3) if k in events]
    target = int(s["PERIOD"]) * 10000 - (60 * int(s["MINUTES_REMAINING"]) + int(s["SECONDS_REMAINING"]))
    if not eids:
        row["reject_reason"] = "no tracking event"
        return row, None
    best, reason = None, "no hand-off->hoop arc"
    for eid in eids:
        arr = events.get(eid)
        if arr is None:
            continue
        t, b, players, clk = arr
        if pid not in players:
            continue
        sh = players[pid]
        for cand in find_shots(t, b, sh):
            dclk = abs(clk[cand[0]] - target)
            if dclk > max_dclk:
                if reason == "no hand-off->hoop arc":
                    reason = "no arc at the shot-chart time"
                continue
            r = shot_record(t, b, sh, shot=cand)
            if isinstance(r, str):
                reason = r
                continue
            if best is None or dclk < best[0]:
                best = (dclk, r)
    arc = None
    if best is not None:
        r = best[1]
        row.update({k: r[k] for k in FEATURE_KEYS})
        row["clock_diff_s"] = float(best[0])
        chart = np.hypot(row["chart_x_ft"], row["chart_y_ft"])
        row["tracked"] = bool(abs(r["shooter_distance_ft"] - chart) < loc_tol)
        reason = None if row["tracked"] else "shooter not at shot-chart location"
        if row["tracked"]:
            arc = {k: r[k] for k in ARC_KEYS}
            if drag:
                d = drag_refit_fast(r)
                if d is None:
                    row["tracked"], reason = False, "drag refit does not reach the rim"
                else:
                    row.update(d)
    row["reject_reason"] = reason
    return row, arc


def process_game_json(game: dict, chart: dict[str, list[dict]], drag: bool = True):
    gid = str(int(game["gameid"]))
    ev = GameEvents(game)
    rows, arcs = [], []
    for s in chart.get(gid, []):
        row, arc = match_shot(ev, s, drag=drag)
        rows.append(row)
        if arc is not None:
            arcs.append({"game_id": gid, "event_id": row["event_id"], "player_id": row["player_id"], **arc})
    return gid, rows, arcs


def process_archive(archive: str, chart: dict, cache_dir: str, drag: bool = True) -> dict:
    """Extract one .7z, process all its attempts, write <cache>/<archive>.rows.json and
    .arcs.jsonl.gz, delete the extracted JSON.  Idempotent (skips if cached)."""
    import py7zr
    base = os.path.basename(archive).replace(".7z", "")
    out_rows = os.path.join(cache_dir, base + ".rows.json")
    if os.path.exists(out_rows):
        return {"archive": base, "cached": True}
    tmp = tempfile.mkdtemp(dir=cache_dir)
    try:
        with py7zr.SevenZipFile(archive) as z:
            z.extractall(tmp)
        rows, arcs, gids = [], [], []
        for jf in sorted(glob.glob(f"{tmp}/**/*.json", recursive=True)):
            with open(jf) as fh:
                game = json.load(fh)
            os.remove(jf)
            gid, r, a = process_game_json(game, chart, drag=drag)
            del game
            gids.append(gid)
            rows += r
            arcs += a
        with gzip.open(os.path.join(cache_dir, base + ".arcs.jsonl.gz"), "wt") as fh:
            for a in arcs:
                fh.write(json.dumps(a) + "\n")
        tmp_out = out_rows + ".tmp"
        with open(tmp_out, "w") as fh:
            json.dump({"archive": base, "game_ids": gids, "rows": rows}, fh)
        os.replace(tmp_out, out_rows)
        return {"archive": base, "n": len(rows), "tracked": int(sum(r["tracked"] for r in rows))}
    except Exception as ex:  # noqa: BLE001
        return {"archive": base, "error": repr(ex)}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


_CHART: dict = {}
_CACHE = ""


def _init(chart_path, cache_dir, min_dist):
    global _CHART, _CACHE
    _CHART, _CACHE = load_chart(chart_path, min_dist), cache_dir


def _work(archive):
    return process_archive(archive, _CHART, _CACHE)


def run_extraction(archives, chart_path, cache_dir, workers=2, min_dist=8.0, log=print):
    """Process archives in parallel (<= `workers` processes); results are cached per archive."""
    from multiprocessing import Pool
    os.makedirs(cache_dir, exist_ok=True)
    todo = [a for a in archives if not os.path.exists(
        os.path.join(cache_dir, os.path.basename(a).replace(".7z", "") + ".rows.json"))]
    log(f"{len(archives)} archives, {len(archives) - len(todo)} cached, {len(todo)} to process")
    if todo:
        with Pool(workers, initializer=_init, initargs=(chart_path, cache_dir, min_dist), maxtasksperchild=20) as pool:
            for i, res in enumerate(pool.imap_unordered(_work, todo), 1):
                log(f"[{i}/{len(todo)}] {res}")


def load_table(cache_dir, archives=None):
    """Concatenate cached per-archive rows into a list of dicts (one per chart attempt).
    Games that appear in two archives (should not happen) are kept once."""
    import pandas as pd
    files = sorted(glob.glob(os.path.join(cache_dir, "*.rows.json")))
    if archives is not None:
        want = {os.path.basename(a).replace(".7z", "") for a in archives}
        files = [f for f in files if os.path.basename(f).replace(".rows.json", "") in want]
    rows, seen = [], set()
    for f in files:
        d = json.load(open(f))
        new = [r for r in d["rows"] if r["game_id"] not in seen]
        seen.update(d["game_ids"])
        rows += new
    df = pd.DataFrame(rows)
    return df
