"""
Calendar/regime feature encoding for the RL state (Report 02 Section 4). One-hot for hour-of-day
and day-of-week, per the professor's explicit suggestion, rather than a cyclical (sin/cos)
encoding: Report 01 found a highly significant, non-smooth intraday effect (p<1e-12 for all three
coins), so there is no reason to presuppose the effect is shaped like a sine wave the way a
cyclical encoding would. One-hot lets the network learn a fully free-form value per hour/weekday
without that smoothness assumption, at the cost of more dimensions (24+7=31 vs. 4 for sin/cos) --
not a data-efficiency concern at this project's scale (millions of training ticks).

Applied as a transform when episodes are loaded for training, not baked into the stored parquet
files: `hour` (0-23) and `dow` (0-6) are already present as raw integer columns in every episode
file (episode_construction_full.py), so this needs no rebuild of the episode corpus.

Run this file directly to sanity-check the encoding against real episode data.
"""

from pathlib import Path

import numpy as np
import pandas as pd

N_HOURS = 24
N_DOW = 7


def one_hot_calendar_features(df: pd.DataFrame) -> np.ndarray:
    """df must have integer 'hour' (0-23) and 'dow' (0-6) columns. Returns (len(df), 31) float32
    array: columns 0-23 are the hour one-hot, columns 24-30 are the day-of-week one-hot."""
    hour = df['hour'].to_numpy()
    dow = df['dow'].to_numpy()
    if hour.min() < 0 or hour.max() > 23:
        raise ValueError(f"hour out of [0,23] range: min={hour.min()}, max={hour.max()}")
    if dow.min() < 0 or dow.max() > 6:
        raise ValueError(f"dow out of [0,6] range: min={dow.min()}, max={dow.max()}")

    hour_oh = np.zeros((len(df), N_HOURS), dtype=np.float32)
    hour_oh[np.arange(len(df)), hour] = 1.0
    dow_oh = np.zeros((len(df), N_DOW), dtype=np.float32)
    dow_oh[np.arange(len(df)), dow] = 1.0
    return np.concatenate([hour_oh, dow_oh], axis=1)


if __name__ == '__main__':
    REPO = Path(__file__).resolve().parent.parent.parent
    df = pd.read_parquet(REPO / 'data/processed/episodes/2025-12-01_BTC_h06_70ms.parquet',
                          columns=['hour', 'dow'])
    feats = one_hot_calendar_features(df)
    print(f"shape: {feats.shape}")
    print(f"hour column check: all rows are hour=6 -> column 6 should be all 1s, others all 0s")
    print(f"  column 6 sum: {feats[:, 6].sum()} (should equal {len(df)})")
    print(f"  other hour columns sum: {feats[:, [h for h in range(24) if h != 6]].sum()} (should be 0)")
    print(f"  dow columns sum per column: {feats[:, 24:].sum(axis=0)}")
    print(f"  each row sums to 2 (one hour + one dow): {np.allclose(feats.sum(axis=1), 2.0)}")
