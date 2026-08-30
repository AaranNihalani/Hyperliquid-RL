"""
Rolling walk-forward train/test split for RL training (Report 02 revision, per the professor's
follow-up call: "problem of too few testing windows, flip by using 72 episodes (3 days), test
next 24 - intraweek seasonality"). Replaces the old single fixed test week (Report 02's original
Section 6.2), which could not validate cross-regime generalization since all four test days
happened to be low-volatility-tercile for every coin.

This module does NOT train anything -- it only defines which of the 1,368 per-hour episode
parquet files (src/research/episodes/episode_construction_full.py's output) belong to each
fold's train set and which belong to its test set. Downstream RL training scripts (primary and
secondary agents) consume the resulting manifest to know what to load for a given fold.

Design, resolved from real numbers rather than guessed:
- A "fold" spans all 3 coins together, not one fold per coin: 72 train hours across BTC+ETH+SOL's
  combined candidate roster averages ~12,168 training episodes/fold (candidate-hour rows),
  matching the professor's own back-of-envelope "~15,000" figure far more closely than a
  per-coin-only fold would (~4,000-4,800/fold, off by 3x). This also keeps every coin's agent
  evaluated on the exact same calendar day for a given fold, which matters for later comparing
  behaviour across coins on the same regime/day-of-week.
- Folds slide by one clean trading day at a time (maximal overlap, maximal test-fold count),
  the standard walk-forward scheme: fold k trains on CLEAN_DAYS[k:k+3], tests on CLEAN_DAYS[k+3].
- CLEAN_DAYS is Report 01's 19-day clean weekday universe (Section 5) -- the same list
  episode_construction_full.py already builds on. Adjacent entries in this list are not always
  adjacent calendar dates (weekends are excluded), so some folds' 3 "days" span a real weekend
  gap and some don't; this is stated explicitly rather than left implicit, since it means not
  every fold has identical intraday continuity between its last train hour and first test hour.
- 19 days, window=3 train + 1 test, sliding by 1: 19-3-1+1 = 16 folds total.

Run from repo root.
"""

import sys
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent.parent
EPISODES_DIR = REPO / 'data' / 'processed' / 'episodes'
OUT_DIR = REPO / 'data' / 'processed'

sys.path.insert(0, str(REPO))

import pandas as pd

COINS = ['BTC', 'ETH', 'SOL']
TICK_MS = 70
TRAIN_DAYS_PER_FOLD = 3
TEST_DAYS_PER_FOLD = 1

# Report 01's 19-day clean weekday universe (Section 5), same list episode_construction_full.py
# builds on: the 22 weekdays in the 30-day trading-day window, minus Dec 24/25 and the trading
# day covering Dec 31 (starts Dec 30), all three excluded for measured festival/holiday effects.
CLEAN_DAYS = ['2025-12-01', '2025-12-02', '2025-12-03', '2025-12-04', '2025-12-05',
              '2025-12-08', '2025-12-09', '2025-12-10', '2025-12-11', '2025-12-12',
              '2025-12-15', '2025-12-16', '2025-12-17', '2025-12-18', '2025-12-19',
              '2025-12-22', '2025-12-23', '2025-12-26', '2025-12-29']


def log(msg):
    print(msg, flush=True)


def build_fold_manifest():
    n_folds = len(CLEAN_DAYS) - TRAIN_DAYS_PER_FOLD - TEST_DAYS_PER_FOLD + 1
    rows = []
    for fold_id in range(n_folds):
        train_days = CLEAN_DAYS[fold_id: fold_id + TRAIN_DAYS_PER_FOLD]
        test_days = CLEAN_DAYS[fold_id + TRAIN_DAYS_PER_FOLD:
                                fold_id + TRAIN_DAYS_PER_FOLD + TEST_DAYS_PER_FOLD]
        # a fold's 3 train days span a real weekend gap if they are not 3 consecutive calendar
        # dates -- flagged per fold rather than silently ignored, since it means the last train
        # hour and first test hour are not always temporally adjacent either.
        spans_gap = (pd.Timestamp(train_days[-1]) - pd.Timestamp(train_days[0])).days != 2
        for split, days in [('train', train_days), ('test', test_days)]:
            for date in days:
                for coin in COINS:
                    for hour in range(24):
                        fname = f'{date}_{coin}_h{hour:02d}_{TICK_MS}ms.parquet'
                        path = EPISODES_DIR / fname
                        rows.append({
                            'fold_id': fold_id, 'split': split, 'coin': coin,
                            'date': date, 'hour': hour, 'file_path': str(path),
                            'file_exists': path.exists(), 'spans_weekend_gap': spans_gap,
                        })
    manifest = pd.DataFrame(rows)
    return manifest, n_folds


if __name__ == '__main__':
    manifest, n_folds = build_fold_manifest()
    log(f"Built manifest: {n_folds} folds, {len(manifest):,} (fold, split, coin, date, hour) rows")

    missing = manifest[~manifest['file_exists']]
    if len(missing):
        log(f"WARNING: {len(missing)} expected files are missing:")
        log(missing[['date', 'coin', 'hour']].drop_duplicates().to_string())
    else:
        log("All referenced per-hour parquet files exist on disk.")

    n_gap_folds = manifest.groupby('fold_id')['spans_weekend_gap'].first().sum()
    log(f"{n_gap_folds}/{n_folds} folds span a weekend gap in their 3 train days.")

    log("\nPer-fold train episode-row counts (sum of rows across all candidate-hour files, "
        "all 3 coins combined) -- sanity check against the professor's back-of-envelope ~15,000:")
    for fold_id in range(n_folds):
        train_files = manifest[(manifest['fold_id'] == fold_id) & (manifest['split'] == 'train')
                                & manifest['file_exists']]['file_path']
        n_episodes = 0
        for fp in train_files:
            df = pd.read_parquet(fp, columns=['episode_id'])
            n_episodes += df['episode_id'].nunique()
        log(f"  fold {fold_id}: train days {CLEAN_DAYS[fold_id:fold_id+TRAIN_DAYS_PER_FOLD]}, "
            f"{n_episodes:,} distinct candidate-hour episodes")

    out = OUT_DIR / 'rolling_fold_manifest.parquet'
    manifest.to_parquet(out)
    log(f"\nSaved {out}")
