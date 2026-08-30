"""
Timestamp-granularity diagnostic (Report 00 Section 2.4): confirms that order_statuses' nanosecond-
formatted `ts` field reflects block-production granularity, not genuine sub-block timing, by
comparing a busy hour and a quiet hour on the same day and checking whether the gap between
distinct timestamps tracks message volume (it does not -- it tracks block time).

Run from repo root.
"""

import sys
from pathlib import Path

REPO   = Path(__file__).resolve().parent.parent.parent.parent
ORDERS = REPO / 'data' / 'order_statuses'
MAPDIR = REPO / 'data' / 'mapdir'

sys.path.insert(0, str(REPO))

import numpy as np
from src.data.read_data import read_orders

DATE = '2025-12-15'
COIN = 'btc'
HOURS = {'busy': 15, 'quiet': 6}


def hour_stats(hour):
    df = read_orders(str(ORDERS), str(MAPDIR), date=DATE, hour=hour, coin=COIN,
                      apply_labels=False, columns=['ts'])
    ts = np.sort(df['ts'].to_numpy().view('int64'))
    uniq, counts = np.unique(ts, return_counts=True)
    gaps_ms = np.diff(uniq) / 1e6
    return dict(n=len(df), n_uniq=len(uniq), mean=len(df) / len(uniq),
                median_count=np.median(counts), median_gap_ms=np.median(gaps_ms))


if __name__ == '__main__':
    for label, hour in HOURS.items():
        s = hour_stats(hour)
        print(f"{label} hour ({hour}:00 UTC, {DATE}, {COIN.upper()}): "
              f"{s['n']:,} records, {s['n_uniq']:,} distinct ts, "
              f"mean {s['mean']:.1f}/ts (median count {s['median_count']:.0f}), "
              f"median gap between distinct ts = {s['median_gap_ms']:.1f}ms")
