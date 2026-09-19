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
    """df must have an integer 'hour' (0-23) column. Returns (len(df), 24) float32 hour-of-day
    one-hot. Day-of-week is deliberately NOT encoded: under the rolling 3-day-train/1-day-test
    split the test weekday never appears in training, so its input weights would never be trained
    (Report 03 Section 3.14)."""
    hour = df['hour'].to_numpy()
    if hour.min() < 0 or hour.max() > 23:
        raise ValueError(f"hour out of [0,23] range: min={hour.min()}, max={hour.max()}")
    hour_oh = np.zeros((len(df), N_HOURS), dtype=np.float32)
    hour_oh[np.arange(len(df)), hour] = 1.0
    return hour_oh


if __name__ == '__main__':
    REPO = Path(__file__).resolve().parent.parent.parent
    df = pd.read_parquet(REPO / 'data/processed/episodes/2025-12-01_BTC_h06_70ms.parquet', columns=['hour'])
    feats = one_hot_calendar_features(df)
    print(feats.shape, feats[:, 6].sum() == len(df), feats.sum(axis=1).min() == 1.0)
