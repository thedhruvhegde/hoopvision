r"""Self-contained HTML reports: one session, or trends across sessions.

Every chart is a matplotlib figure inlined as SVG.  There are no external
scripts, fonts or images, so a report opens offline and can be mailed as one
file.  Hover tooltips use native SVG ``<title>`` elements: each data mark is
drawn with a matplotlib ``gid``, and the ``<title>`` is injected into that group
after rendering.

Session report:
    * headline tiles (FG% from the video labels, attempts, entry angle, depth/lateral sd)
    * coaching cues (``coaching.coaching_cues``)
    * shot chart on a FIBA half court, made/missed markers
    * rim-plane scatter: lateral vs depth error at the rim plane, with the rim
      and the clean-entry ellipse (semi-axes R - r_b and R - r_b / sin theta)
      at the session's mean entry angle
    * release consistency: speed vs distance (with the fitted trend),
      release angle and entry angle per shot
    * FG% by zone, the full shot table and the session calibration
Trend report: one small-multiple panel per metric against session date, plus a table.
"""
from __future__ import annotations

import html
import io
import re
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .. import constants as C  # noqa: E402
from .coaching import Cue, SessionStats, coaching_cues, depth_tolerance, LATERAL_TOLERANCE, session_stats  # noqa: E402
from .shots import MIN_VIEW_ANGLE, ShotRecord  # noqa: E402
from .zones import CORNER_X, PAINT_R, THREE_R  # noqa: E402

MADE = "#2a78d6"
MISSED = "#eb6834"
UNKNOWN = "#8a8984"
INK = "#52514e"
GRID = "#e4e3df"
LINE = "#b9b8b2"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": LINE, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "svg.fonttype": "none", "font.family": "DejaVu Sans"})


# ------------------------------------------------------------------ helpers
def _esc(x) -> str:
    return html.escape(str(x))


def _fmt(v, nd=1, scale=1.0, unit="") -> str:
    try:
        if v is None or not np.isfinite(v):
            return "-"
    except TypeError:
        return "-"
    return f"{scale * v:.{nd}f}{unit}"


def _svg(fig, titles: dict[str, str] | None = None) -> str:
    """Figure -> inline SVG string, with <title> tooltips for groups whose gid is in `titles`."""
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    s = buf.getvalue()
    s = s[s.index("<svg"):]
    s = re.sub(r'<svg([^>]*?)width="[^"]*" height="[^"]*"', r'<svg\1', s, count=1)
    s = s.replace("<svg", '<svg class="chart" role="img"', 1)
    for gid, t in (titles or {}).items():
        s = s.replace(f'<g id="{gid}">', f'<g id="{gid}"><title>{_esc(t)}</title>', 1)
    return s


def _color(s: ShotRecord) -> str:
    return MADE if s.outcome == "made" else MISSED if s.outcome == "missed" else UNKNOWN


def _marker(s: ShotRecord) -> str:
    return "o" if s.outcome == "made" else "X" if s.outcome == "missed" else "s"


def _tip(s: ShotRecord) -> str:
    return (f"Shot {s.shot_index + 1} ({s.outcome}) - {s.zone}, {_fmt(s.shot_distance, 1)} m; "
            f"release {_fmt(s.release_height, 2)} m, {_fmt(s.release_speed, 2)} m/s at {_fmt(s.release_angle)} deg; "
            f"entry {_fmt(s.entry_angle)} deg, depth {_fmt(s.depth_err, 0, 100)} cm, "
            f"lateral {_fmt(s.lateral_err, 0, 100)} cm; predicted P(make) {_fmt(s.p_make, 2)}")


def _line_of_sight(s: ShotRecord) -> bool:
    return bool(np.isfinite(s.view_angle) and s.view_angle < MIN_VIEW_ANGLE)


def _legend_handles(ax, loc="upper right"):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=MADE, ms=7, label="made"),
         Line2D([], [], marker="X", ls="", color=MISSED, ms=7, label="missed")]
    ax.legend(handles=h, frameon=True, framealpha=0.9, edgecolor="none", loc=loc, fontsize=8)


# ------------------------------------------------------------------ figures
def draw_half_court(ax, three_r: float = THREE_R) -> None:
    """FIBA half court in the world frame (rim centre at the origin, baseline at y = -1.575)."""
    kw = dict(color=LINE, lw=1.2, zorder=1)
    yb = -1.575
    ax.plot([-7.5, 7.5], [yb, yb], **kw)
    ax.plot([-2.45, -2.45, 2.45, 2.45], [yb, 5.8 + yb, 5.8 + yb, yb], **kw)
    a = np.linspace(0, np.pi, 100)
    ax.plot(1.8 * np.cos(a), 5.8 + yb + 1.8 * np.sin(a), **kw)
    # three-point line: corner straights at |x| = CORNER_X, then the arc
    y_join = np.sqrt(max(three_r ** 2 - CORNER_X ** 2, 0))
    a0 = np.arctan2(y_join, CORNER_X)
    a = np.linspace(a0, np.pi - a0, 120)
    ax.plot(three_r * np.cos(a), three_r * np.sin(a), **kw)
    for sx in (-1, 1):
        ax.plot([sx * CORNER_X, sx * CORNER_X], [yb, y_join], **kw)
    ax.plot([-0.9, 0.9], [C.BACKBOARD_Y, C.BACKBOARD_Y], color=INK, lw=2, zorder=1)
    ax.add_patch(plt.Circle((0, 0), C.RIM_RADIUS, fill=False, color=MISSED, lw=1.5, zorder=1))
    ax.add_patch(plt.Circle((0, 0), PAINT_R, fill=False, color=GRID, lw=1, ls="--", zorder=0))
    ax.set_aspect("equal")
    ax.set_xlim(8, -8)  # +x is the shooter's LEFT; mirror so the chart reads like looking at the rim
    ax.set_ylim(yb - 0.3, 8.6)
    ax.axis("off")


def fig_shot_chart(shots: list[ShotRecord]) -> str:
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    draw_half_court(ax)
    titles = {}
    for s in shots:
        if not np.isfinite(s.release_x):
            continue
        gid = f"sc-{s.shot_index}"
        ax.plot([s.release_x], [s.release_y], marker=_marker(s), ms=9, color=_color(s), mec="white", mew=1.2,
                ls="", zorder=3, gid=gid)
        ax.annotate(str(s.shot_index + 1), (s.release_x, s.release_y), xytext=(6, 5), textcoords="offset points",
                    fontsize=7, color=INK)
        titles[gid] = _tip(s)
    ax.text(7.8, 8.3, "shooter's left", ha="left", fontsize=8, color=INK)
    ax.text(-7.8, 8.3, "shooter's right", ha="right", fontsize=8, color=INK)
    _legend_handles(ax, "lower right")
    return _svg(fig, titles)


def _ellipse(ax, a_x, a_y, **kw):
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(a_x * np.cos(t), a_y * np.sin(t), **kw)


def fig_rim_plane(shots: list[ShotRecord], st: SessionStats) -> str:
    """Lateral (x) vs depth (y) error at the rim plane [cm]; + depth = long, + lateral = left."""
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    R = 100 * C.RIM_RADIUS
    _ellipse(ax, R, R, color=LINE, lw=1.5)
    th = st.values.get("entry_angle", (np.nan,))[0]
    if np.isfinite(th) and depth_tolerance(th) > 0:
        _ellipse(ax, 100 * LATERAL_TOLERANCE, 100 * depth_tolerance(th), color=MADE, lw=1, ls="--")
        ax.text(0, 100 * depth_tolerance(th) + 1.2, f"clean entry at {th:.0f} deg", ha="center", fontsize=7,
                color=INK)
    ax.axhline(0, color=GRID, lw=0.8, zorder=0)
    ax.axvline(0, color=GRID, lw=0.8, zorder=0)
    titles = {}
    xs, ys = [], []
    for s in shots:
        if not (s.reaches_rim and np.isfinite(s.depth_err)) or _line_of_sight(s):
            continue
        gid = f"rp-{s.shot_index}"
        x, y = 100 * s.lateral_err, 100 * s.depth_err
        xs.append(x)
        ys.append(y)
        ax.plot([x], [y], marker=_marker(s), ms=8, color=_color(s), mec="white", mew=1, ls="", zorder=3, gid=gid)
        titles[gid] = _tip(s)
    if len(xs) >= 3:
        mx, my, sx, sy = np.mean(xs), np.mean(ys), np.std(xs, ddof=1), np.std(ys, ddof=1)
        ax.plot([mx], [my], marker="+", ms=12, color=INK, mew=1.5, zorder=4)
        t = np.linspace(0, 2 * np.pi, 200)
        ax.plot(mx + sx * np.cos(t), my + sy * np.sin(t), color=INK, lw=0.8, ls=":")
        ax.text(0.02, 0.02, f"+ mean; dotted = 1 sd ({sx:.0f} x {sy:.0f} cm)", transform=ax.transAxes,
                fontsize=7, color=INK)
    lim = max(40.0, 1.15 * max([abs(v) for v in xs + ys] or [0]))
    ax.set_xlim(lim, -lim)  # shooter's left on the left of the chart, as on the court chart
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("lateral error at the rim [cm]  (left | right)")
    ax.set_ylabel("depth error [cm]  (short - | + long)")
    _legend_handles(ax)
    return _svg(fig, titles)


def fig_release(shots: list[ShotRecord]) -> str:
    ok = [s for s in shots if s.ok]
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.0))
    titles = {}
    d = np.array([s.shot_distance for s in ok], float)
    v = np.array([s.release_speed for s in ok], float)
    m = np.isfinite(d) & np.isfinite(v)
    if m.sum() >= 3 and np.ptp(d[m]) > 0.5:
        c = np.polyfit(d[m], v[m], 1)
        xx = np.linspace(d[m].min(), d[m].max(), 10)
        axs[0].plot(xx, np.polyval(c, xx), color=LINE, lw=1.5, zorder=1)
    panels = [(axs[0], lambda s: s.shot_distance, lambda s: s.release_speed, "distance [m]", "release speed [m/s]"),
              (axs[1], lambda s: s.shot_index + 1, lambda s: s.release_angle, "shot #", "release angle [deg]"),
              (axs[2], lambda s: s.shot_index + 1, lambda s: s.entry_angle, "shot #", "entry angle [deg]")]
    for p, (ax, fx, fy, xl, yl) in enumerate(panels):
        for s in ok:
            if not (np.isfinite(fx(s)) and np.isfinite(fy(s))):
                continue
            gid = f"rel{p}-{s.shot_index}"
            ax.plot([fx(s)], [fy(s)], marker=_marker(s), ms=7, color=_color(s), mec="white", mew=1, ls="",
                    gid=gid, zorder=3)
            titles[gid] = _tip(s)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axs[2].axhspan(45, 50, color=MADE, alpha=0.08, lw=0)
    axs[2].text(0.02, 0.95, "45-50 deg target", transform=axs[2].transAxes, fontsize=7, color=INK, va="top")
    _legend_handles(axs[0], "lower right")
    fig.tight_layout()
    return _svg(fig, titles)


# ------------------------------------------------------------------ html
CSS = """
:root{color-scheme:light;--bg:#f6f6f4;--card:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--rule:#e4e3df;
--made:#2a78d6;--missed:#eb6834;--accent:#2a78d6}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--bg:#121211;--card:#1a1a19;
--ink:#f0efec;--ink2:#c3c2b7;--rule:#33332f;--made:#3987e5;--missed:#d95926;--accent:#3987e5}}
:root[data-theme="dark"]{color-scheme:dark;--bg:#121211;--card:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--rule:#33332f;
--made:#3987e5;--missed:#d95926;--accent:#3987e5}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1080px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:26px;margin:0 0 4px} h2{font-size:18px;margin:32px 0 10px} .sub{color:var(--ink2);margin:0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:20px 0}
.tile{background:var(--card);border:1px solid var(--rule);border-radius:10px;padding:12px 14px}
.tile .k{font-size:12px;color:var(--ink2)} .tile .v{font-size:24px;font-weight:600}
.tile .n{font-size:12px;color:var(--ink2)}
.cues{list-style:none;padding:0;margin:0;display:grid;gap:10px}
.cues li{background:var(--card);border:1px solid var(--rule);border-left:4px solid var(--accent);border-radius:8px;
padding:10px 14px} .cues li.p1{border-left-color:var(--missed)} .cues b{display:block}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px}
figure{margin:0;background:#fff;border:1px solid var(--rule);border-radius:10px;padding:10px;overflow:hidden}
figcaption{font-size:13px;color:#52514e;margin-top:6px}
svg.chart{width:100%;height:auto;display:block}
.tablewrap{overflow-x:auto;background:var(--card);border:1px solid var(--rule);border-radius:10px}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
th,td{padding:6px 8px;border-bottom:1px solid var(--rule);text-align:right;white-space:nowrap}
th:first-child,td:first-child,td.l,th.l{text-align:left} th{color:var(--ink2);font-weight:600}
.badge{display:inline-block;padding:0 6px;border-radius:9px;font-size:12px;border:1px solid currentColor}
.made{color:var(--made)} .missed{color:var(--missed)} .unknown{color:var(--ink2)}
.note{font-size:13px;color:var(--ink2)}
"""


def _page(title: str, body: str) -> str:
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{_esc(title)}</title><style>{CSS}</style></head><body><main>{body}</main></body></html>")


def _tile(k: str, v: str, n: str = "") -> str:
    return f'<div class="tile"><div class="k">{_esc(k)}</div><div class="v">{_esc(v)}</div><div class="n">{_esc(n)}</div></div>'


def _cues_html(cues: list[Cue]) -> str:
    return '<ul class="cues">' + "".join(
        f'<li class="p{c.priority}"><b>{_esc(c.title)}</b>{_esc(c.text)}</li>' for c in cues) + "</ul>"


def _zone_table(st: SessionStats) -> str:
    rows = sorted(st.zones.items(), key=lambda kv: -kv[1][1])
    body = "".join(f'<tr><td class="l">{_esc(z or "?")}</td><td>{m}/{a}</td><td>{100 * m / a:.0f}%</td></tr>'
                   for z, (m, a) in rows)
    return f'<div class="tablewrap"><table><tr><th class="l">zone</th><th>made/att</th><th>FG%</th></tr>{body}</table></div>'


def _shot_table(shots: list[ShotRecord]) -> str:
    head = ("<tr><th>#</th><th>time</th><th class='l'>zone</th><th>dist m</th><th>rel h m</th><th>speed m/s</th>"
            "<th>rel angle</th><th>apex m</th><th>entry angle</th><th>depth cm</th><th>lateral cm</th>"
            "<th>P(make) pre-rim</th><th class='l'>outcome (video)</th></tr>")
    rows = []
    for s in shots:
        if not s.ok:
            rows.append(f"<tr><td>{s.shot_index + 1}</td><td>{_fmt(s.start_frame, 0)}</td>"
                        f"<td class='l' colspan='11'>not measured: {_esc(s.error)}</td></tr>")
            continue
        t = s.release_time
        rows.append(
            f"<tr><td>{s.shot_index + 1}</td><td>{int(t // 60)}:{t % 60:04.1f}</td><td class='l'>{_esc(s.zone)}</td>"
            f"<td>{_fmt(s.shot_distance, 1)}</td><td>{_fmt(s.release_height, 2)}</td><td>{_fmt(s.release_speed, 2)}</td>"
            f"<td>{_fmt(s.release_angle)}</td><td>{_fmt(s.apex, 2)}</td><td>{_fmt(s.entry_angle)}</td>"
            f"<td>{_fmt(s.depth_err, 0, 100)}{'*' if _line_of_sight(s) else ''}</td>"
            f"<td>{_fmt(s.lateral_err, 0, 100)}{'*' if _line_of_sight(s) else ''}</td><td>{_fmt(s.p_make, 2)}</td>"
            f"<td class='l'><span class='badge {s.outcome}'>{_esc(s.outcome)}</span> "
            f"<span class='note'>{_esc(s.outcome_method)}</span></td></tr>")
    return f'<div class="tablewrap"><table>{head}{"".join(rows)}</table></div>'


def session_html(session: dict, shots: list[ShotRecord], st: SessionStats | None = None,
                 cues: list[Cue] | None = None) -> str:
    st = st or session_stats(shots)
    cues = cues if cues is not None else coaching_cues(st)
    v = st.values
    th = v.get("entry_angle", (np.nan, np.nan))
    tiles = "".join([
        _tile("FG% (from video)", _fmt(st.fg_pct, 0, unit="%"), f"{st.makes}/{st.n_labelled} labelled"),
        _tile("attempts", str(st.n_attempts), f"{st.n_analyzed} measured"),
        _tile("entry angle", _fmt(th[0], 1, unit=" deg"), f"sd {_fmt(th[1], 1)} deg"),
        _tile("depth sd", _fmt(v.get("depth_err", (0, np.nan))[1], 0, 100, " cm"),
              f"mean {_fmt(v.get('depth_err', (np.nan,))[0], 0, 100, ' cm')} (+long)"),
        _tile("left/right sd", _fmt(v.get("lateral_err", (0, np.nan))[1], 0, 100, " cm"),
              f"mean {_fmt(v.get('lateral_err', (np.nan,))[0], 0, 100, ' cm')} (+left)"),
        _tile("release speed sd", _fmt(st.speed_resid_sd_pct, 1, unit="%"), "after distance trend"),
        _tile("release angle sd", _fmt(st.angle_resid_sd, 1, unit=" deg"),
              f"mean {_fmt(v.get('release_angle', (np.nan,))[0], 1)} deg"),
        _tile("release height", _fmt(v.get("release_height", (np.nan,))[0], 2, unit=" m"),
              f"sd {_fmt(v.get('release_height', (0, np.nan))[1], 0, 100)} cm"),
    ])
    cal = session.get("calib_source", "")
    pred = (f"The pre-rim prediction (frozen about 0.2 s before the ball reaches the rim) averaged "
            f"P(make) = {_fmt(st.mean_p_make, 2)}; Brier score against the video outcomes "
            f"{_fmt(st.brier, 3)} (0 = perfect, 0.25 = coin flip).")
    when = session.get("recorded_at", "")
    body = f"""
<h1>{_esc(session.get('player', ''))}: shooting session</h1>
<p class="sub">{_esc(when)} - {_esc(session.get('video_path', ''))}</p>
<div class="tiles">{tiles}</div>
<h2>Coaching cues</h2>{_cues_html(cues)}
<h2>Where you shot from, and where the ball arrived</h2>
<div class="grid2">
<figure>{fig_shot_chart(shots)}<figcaption>Release point on the floor (FIBA court, looking at the basket).
Hover a marker for its numbers.</figcaption></figure>
<figure>{fig_rim_plane(shots, st)}<figcaption>Where the ball's centre crossed the rim plane relative to the rim
centre ({st.n_rim_reliable} shots with reliable geometry). Solid circle: the rim. Dashed: clean-entry zone at your mean entry angle
(depth half-width R - r_b / sin theta).</figcaption></figure>
</div>
<h2>Release consistency</h2>
<figure>{fig_release(shots)}<figcaption>Release speed must grow with distance (grey line = your trend);
consistency is the scatter around it.</figcaption></figure>
<h2>By zone</h2>{_zone_table(st)}
<h2>All shots</h2>{_shot_table(shots)}
<p class="note">* shot travels within {MIN_VIEW_ANGLE:.0f} deg of the camera's line of sight: its rim-plane values
are unreliable and are left out of the rim-plane chart and statistics. Film from the side of your shooting spots.</p>
<p class="note">{_esc(pred)}</p>
<p class="note">Calibration: {_esc(cal)}. Make/miss labels come from the video (ball passing down through the
hoop, plus the rim-plane crossing of the full observed flight). Metric values come from a single camera
and carry calibration uncertainty; trends between sessions filmed from the same spot are more reliable
than absolute values.</p>"""
    return _page(f"{session.get('player', '')} session", body)


def write_session_report(path: str, session: dict, shots: list[ShotRecord]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(session_html(session, shots))


# ------------------------------------------------------------------ trends
TREND_METRICS = [("FG% (video)", lambda st: st.fg_pct, ""),
                 ("entry angle [deg]", lambda st: st.values["entry_angle"][0], "entry_angle"),
                 ("depth sd [cm]", lambda st: 100 * st.values["depth_err"][1], ""),
                 ("left/right sd [cm]", lambda st: 100 * st.values["lateral_err"][1], ""),
                 ("release speed sd [%]", lambda st: st.speed_resid_sd_pct, ""),
                 ("release angle sd [deg]", lambda st: st.angle_resid_sd, "")]


def _parse_date(s: str) -> datetime:
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        return datetime.min


def fig_trends(dates: list[datetime], stats: list[SessionStats]) -> str:
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 5.2), sharex=True)
    titles = {}
    for p, (ax, (name, fn, _)) in enumerate(zip(axs.ravel(), TREND_METRICS)):
        y = np.array([fn(s) for s in stats], float)
        ok = np.isfinite(y)
        ax.plot(np.array(dates)[ok], y[ok], color=MADE, lw=2, zorder=2)
        for i, (d, yi) in enumerate(zip(dates, y)):
            if np.isfinite(yi):
                gid = f"tr{p}-{i}"
                ax.plot([d], [yi], marker="o", ms=7, color=MADE, mec="white", mew=1.2, ls="", zorder=3, gid=gid)
                titles[gid] = f"{d:%Y-%m-%d}: {name} = {yi:.1f} ({stats[i].n_analyzed} shots)"
        if name.startswith("entry"):
            ax.axhspan(45, 50, color=MADE, alpha=0.08, lw=0)
        ax.set_title(name, fontsize=9, color=INK, loc="left")
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    fig.autofmt_xdate()
    fig.tight_layout()
    return _svg(fig, titles)


def trend_html(player: str, sessions: list[dict], shots_per_session: list[list[ShotRecord]]) -> str:
    stats = [session_stats(s) for s in shots_per_session]
    dates = [_parse_date(s["recorded_at"]) for s in sessions]
    rows = "".join(
        f"<tr><td class='l'>{_esc(s['recorded_at'])}</td><td>{st.n_attempts}</td><td>{_fmt(st.fg_pct, 0, unit='%')}</td>"
        f"<td>{_fmt(st.values['entry_angle'][0])}</td><td>{_fmt(st.values['depth_err'][1], 0, 100)}</td>"
        f"<td>{_fmt(st.values['lateral_err'][1], 0, 100)}</td><td>{_fmt(st.speed_resid_sd_pct, 1)}</td>"
        f"<td>{_fmt(st.angle_resid_sd, 1)}</td><td>{_fmt(st.values['release_height'][0], 2)}</td>"
        f"<td>{_fmt(st.brier, 3)}</td></tr>" for s, st in zip(sessions, stats))
    table = ("<div class='tablewrap'><table><tr><th class='l'>session</th><th>att</th><th>FG%</th>"
             "<th>entry deg</th><th>depth sd cm</th><th>lat sd cm</th><th>speed sd %</th><th>angle sd deg</th>"
             f"<th>rel h m</th><th>Brier</th></tr>{rows}</table></div>")
    latest = coaching_cues(stats[-1]) if stats else []
    total = sum(st.n_attempts for st in stats)
    made = sum(st.makes for st in stats)
    lab = sum(st.n_labelled for st in stats)
    tiles = "".join([_tile("sessions", str(len(sessions))), _tile("shots logged", str(total)),
                     _tile("career FG% (video)", _fmt(100 * made / lab if lab else np.nan, 0, unit="%"),
                           f"{made}/{lab}")])
    chart = fig_trends(dates, stats) if len(sessions) else ""
    body = f"""
<h1>{_esc(player)}: progress across sessions</h1>
<p class="sub">{_esc(sessions[0]['recorded_at'] if sessions else '')} to {_esc(sessions[-1]['recorded_at'] if sessions else '')}</p>
<div class="tiles">{tiles}</div>
<h2>Trends</h2><figure>{chart}<figcaption>Lower is better for every sd; the shaded band is the 45-50 deg
entry-angle target. Hover a point for the session.</figcaption></figure>
<h2>Sessions</h2>{table}
<h2>Cues from the latest session</h2>{_cues_html(latest)}"""
    return _page(f"{player} trends", body)


def write_trend_report(path: str, player: str, sessions: list[dict], shots_per_session: list[list[ShotRecord]]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(trend_html(player, sessions, shots_per_session))
