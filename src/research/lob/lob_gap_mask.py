"""
Mask the reconstructed order-book snapshots inside trade-feed outages (data/processed/trade_gaps.csv, from trade_gap_scan.py).

The raw trade files have silent outages (12-12 17:40-18:16, 12-15 12:27-12:47, 12-18 14:36-14:53, 15:09-15:33, 15:40-15:59 UTC, identical on
all three coins).  The reconstruction times book_diffs rows (which carry no timestamps) from trades that name the maker order; with no
trades there are no anchors, rows are spread linearly between the anchors either side of the outage, and the snapshots inside it are not
a valid book (BTC 12-18: bid/ask frozen ~88 bps above the trades for 22 minutes).  Snapshots from the outage start to MARGIN_S after its end
are set to NaN, which every downstream consumer treats as an invalid tick (episode starts, decisions and replays require a valid book).
The original files are kept in data/processed/lob_snapshots_highfreq_v2_prepatch/ and are the input on every run (idempotent).
Run from repo root, then rebuild episodes for the affected days.
"""
import shutil
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[3]
V2 = REPO / 'data/processed/lob_snapshots_highfreq_v2'
PRE = REPO / 'data/processed/lob_snapshots_highfreq_v2_prepatch'
MARGIN_S = 60


def main():
    gaps = pd.read_csv(REPO / 'data/processed/trade_gaps.csv', parse_dates=['start', 'end'])
    PRE.mkdir(exist_ok=True)
    for (day, coin), g in gaps.groupby(['day', 'coin']):
        f = V2 / f'{day}_{coin}_1000ms.parquet'; b = PRE / f.name
        if not b.exists(): shutil.copy2(f, b)
        s = pd.read_parquet(b); t = pd.to_datetime(s.tick_time); m = np.zeros(len(s), bool)
        for _, r in g.iterrows():
            m |= ((t >= r.start) & (t <= r.end + pd.Timedelta(seconds=MARGIN_S))).to_numpy()
        cols = [c for c in s.columns if c != 'tick_time']; s.loc[m, cols] = np.nan
        s.to_parquet(f); print(day, coin, 'masked', int(m.sum()), 's')


if __name__ == '__main__':
    main()
