#!/usr/bin/env python3
"""League-scale SportVU shooting-skill analysis (2015-16, games through Jan 23 2016).

    # full run: extract every archive once for all shooters (2 workers), then analyse
    python scripts/league_analysis.py --data data/sportvu_src/nba-movement-data --out results/league
    # quick run on a random subset of games
    python scripts/league_analysis.py --max-games 20 --out /tmp/league_quick
    # analysis only, from an existing shot table
    python scripts/league_analysis.py --skip-extract --out results/league

Stages: (1) hoopvision.analytics.extract -> per-archive cache -> shots table
(results/league/shots.csv.gz); (2) hoopvision.analytics.skill (empirical-Bayes skill model,
arc-based expected FG%); (3) hoopvision.analytics.reliability (split-half reliability vs
attempts, first-half -> second-half predictive validity); (4) report + figures.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hoopvision.analytics import extract  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sportvu_src/nba-movement-data")
    ap.add_argument("--cache", default="data/sportvu_src/league_cache")
    ap.add_argument("--out", default="results/league")
    ap.add_argument("--max-games", type=int, default=0, help="random subset of archives (0 = all available)")
    ap.add_argument("--archives", nargs="*", help="explicit archive list (overrides --data)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-extract", action="store_true")
    ap.add_argument("--extract-only", action="store_true")
    ap.add_argument("--n-split", type=int, default=200, help="random split-halves per attempt level")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    archives = a.archives or sorted(glob.glob(os.path.join(a.data, "data", "*.7z")))
    if a.max_games and a.max_games < len(archives):
        rng = np.random.default_rng(a.seed)
        archives = sorted(rng.choice(archives, a.max_games, replace=False).tolist())
    chart = os.path.join(a.data, "data", "shots", "shots.csv")
    t0 = time.time()
    if not a.skip_extract:
        extract.run_extraction(archives, chart, a.cache, workers=a.workers,
                               log=lambda m: print(m, flush=True))
        print(f"extraction {time.time() - t0:.0f} s", flush=True)
    df = extract.load_table(a.cache, None if a.skip_extract and not a.max_games and not a.archives else archives)
    df.to_csv(os.path.join(a.out, "shots.csv.gz"), index=False)
    print(f"{df.game_id.nunique()} games, {len(df)} attempts >= 8 ft, {int(df.tracked.sum())} tracked", flush=True)
    if a.extract_only:
        return
    from hoopvision.analytics.report import build_report
    build_report(df, a.out, n_split=a.n_split, n_boot=a.n_boot, seed=a.seed, log=lambda m: print(m, flush=True))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
