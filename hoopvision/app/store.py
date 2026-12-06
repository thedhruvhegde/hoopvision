r"""Persistent shot log in SQLite (stdlib ``sqlite3``).

Schema
------
``sessions``: one row per analysed video.
    id, player, recorded_at (ISO date-time of the practice), analyzed_at,
    video_path, fps, n_frames, width, height,
    calib_source, calib_json (the session camera, schema of ``calib_io``),
    n_shots, runtime_s, notes

``shots``: one row per detected attempt; the columns are the fields of
    ``shots.ShotRecord`` (release x/y/height/speed/angle, apex, entry
    angle/speed, depth/lateral error, pre-rim P(make), video outcome, ...) plus
    session_id and details_json.

Re-analysing the same video for the same player replaces that session
(matched on player + video_path + recorded_at), so the database never
double-counts shots.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import fields
from pathlib import Path

import numpy as np

from .shots import ShotRecord

_SQL_TYPES = {int: "INTEGER", float: "REAL", str: "TEXT", bool: "INTEGER"}

SESSION_COLUMNS = ["player TEXT NOT NULL", "recorded_at TEXT NOT NULL", "analyzed_at TEXT NOT NULL",
                   "video_path TEXT", "fps REAL", "n_frames INTEGER", "width INTEGER", "height INTEGER",
                   "calib_source TEXT", "calib_json TEXT", "n_shots INTEGER", "runtime_s REAL", "notes TEXT"]


def _shot_columns() -> list[tuple[str, str]]:
    cols = []
    for f in fields(ShotRecord):
        if f.name == "details":
            continue
        typ = f.type if isinstance(f.type, type) else eval(f.type, {}, {})  # postponed annotations
        cols.append((f.name, _SQL_TYPES.get(typ, "TEXT")))
    return cols


def connect(path: str | Path) -> sqlite3.Connection:
    con = sqlite3.connect(str(path))
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.execute(f"CREATE TABLE IF NOT EXISTS sessions (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                f"{', '.join(SESSION_COLUMNS)})")
    shot_cols = ", ".join(f"{n} {t}" for n, t in _shot_columns())
    con.execute(f"CREATE TABLE IF NOT EXISTS shots (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                f"session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE, {shot_cols}, "
                f"details_json TEXT)")
    con.execute("CREATE INDEX IF NOT EXISTS shots_session ON shots(session_id)")
    con.execute("CREATE INDEX IF NOT EXISTS sessions_player ON sessions(player, recorded_at)")
    return con


def _clean(v):
    """SQLite-friendly scalars: NaN -> NULL, numpy -> Python."""
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_, bool)):
        return int(v)
    return v


def save_session(con: sqlite3.Connection, session: dict, shots: list[ShotRecord]) -> int:
    """Insert (or replace) a session and its shots; returns the session id."""
    with con:
        con.execute("DELETE FROM sessions WHERE player = ? AND video_path = ? AND recorded_at = ?",
                    (session["player"], session.get("video_path"), session["recorded_at"]))
        names = [c.split()[0] for c in SESSION_COLUMNS]
        cur = con.execute(f"INSERT INTO sessions ({', '.join(names)}) VALUES ({', '.join('?' * len(names))})",
                          [_clean(session.get(n)) for n in names])
        sid = int(cur.lastrowid)
        cols = [n for n, _ in _shot_columns()]
        q = (f"INSERT INTO shots (session_id, {', '.join(cols)}, details_json) "
             f"VALUES ({', '.join('?' * (len(cols) + 2))})")
        for s in shots:
            row = s.as_row()
            con.execute(q, [sid] + [_clean(row[c]) for c in cols] + [json.dumps(s.details, default=_json_default)])
    return sid


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return str(o)


def load_sessions(con: sqlite3.Connection, player: str) -> list[dict]:
    rows = con.execute("SELECT * FROM sessions WHERE player = ? ORDER BY recorded_at, id", (player,)).fetchall()
    return [dict(r) for r in rows]


def load_shots(con: sqlite3.Connection, session_id: int) -> list[ShotRecord]:
    """Shot rows back as ShotRecord objects (NULL -> NaN for float fields)."""
    out = []
    flds = {f.name: f for f in fields(ShotRecord)}
    for r in con.execute("SELECT * FROM shots WHERE session_id = ? ORDER BY shot_index", (session_id,)):
        kw = {}
        for n, f in flds.items():
            if n == "details":
                continue
            v = r[n]
            typ = f.type if isinstance(f.type, type) else eval(f.type, {}, {})
            if typ is float:
                v = np.nan if v is None else float(v)
            elif typ is bool:
                v = bool(v)
            kw[n] = v
        kw["details"] = json.loads(r["details_json"] or "{}")
        out.append(ShotRecord(**kw))
    return out


def players(con: sqlite3.Connection) -> list[str]:
    return [r[0] for r in con.execute("SELECT DISTINCT player FROM sessions ORDER BY player")]
