#!/usr/bin/env python3
"""Per-shooter analysis of 2015-16 SportVU trajectories (location vs trajectory features).

Real data:
    python scripts/sportvu_analysis.py --games data/sportvu/*.json --pbp data/pbp/*.csv \
        --players 201939 201142 --out results/sportvu
    (201939 = Stephen Curry, 201142 = Kevin Durant in NBA stats ids)

Synthetic stand-in (no data needed; exercises the full analysis):
    python scripts/sportvu_analysis.py --synthetic 400 --out results/sportvu_synth
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from hoopvision.data.sportvu import (compare_player, extract_shots, load_game, load_pbp_outcomes,  # noqa: E402
                                     synthetic_sportvu_shots)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", nargs="*", default=[])
    ap.add_argument("--pbp", nargs="*", default=[])
    ap.add_argument("--players", nargs="*", type=int, default=[])
    ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--min-shots", type=int, default=100)
    ap.add_argument("--out", default="results/sportvu")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    groups = {}
    if a.synthetic:
        rng = np.random.default_rng(0)
        # two synthetic "shooters": a high-arc precise one and a flatter, noisier one
        groups["synthetic high-arc"] = synthetic_sportvu_shots(a.synthetic, rng, profile_entry=48, sigma_speed=0.010)
        groups["synthetic flat"] = synthetic_sportvu_shots(a.synthetic, rng, profile_entry=42, sigma_speed=0.016)
    else:
        outcomes = {}
        for p in a.pbp:
            outcomes.update(load_pbp_outcomes(p))
        rows = []
        for gpath in sorted(sum((glob.glob(g) for g in a.games), [])):
            rows += extract_shots(load_game(gpath), outcomes)
        with open(f"{a.out}/shots.json", "w") as fh:
            json.dump(rows, fh)
        pids = a.players or sorted({r["player_id"] for r in rows})
        for pid in pids:
            groups[str(pid)] = [r for r in rows if r["player_id"] == pid]
    lines = ["| shooter | n | FG% | AUC loc. | AUC loc.+traj. | DeLong p | Brier loc. | Brier loc.+traj. | LRT G (p) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, rows in groups.items():
        if len(rows) < a.min_shots:
            continue
        r = compare_player(rows)
        lines.append(f"| {name} | {r['n']} | {100 * r['fg_pct']:.1f} | {r['auc_location']:.3f} | {r['auc_both']:.3f} | "
                     f"{r['delong_p']:.2g} | {r['brier_location']:.4f} | {r['brier_both']:.4f} | {r['lrt_G']:.1f} ({r['lrt_p']:.2g}) |")
    txt = "\n".join(lines)
    with open(f"{a.out}/report.md", "w") as fh:
        fh.write("# Location vs trajectory features (5-fold CV, ridge logistic)\n\n" + txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
