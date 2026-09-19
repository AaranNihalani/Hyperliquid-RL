"""
Scan the trade feed of every trading day and coin for silent gaps (no trade print for longer than a per-coin threshold).  During such a
gap the trade-anchored row timing of the reconstruction has no anchors, so book rows are pushed to the last anchor and the snapshots in
the gap are stale.  Threshold: 10x the coin's 99.9th percentile inter-trade gap on the same day, at least 120 s.
Run from repo root.  Writes data/processed/trade_gaps.csv (day, coin, start, end, seconds).
"""
import glob
from pathlib import Path
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[3]
rows = []
for f in sorted(glob.glob(str(REPO / 'experiments/guo_control/cache/*_*.npz'))):
    day, coin = Path(f).stem.split('_'); z = np.load(f)
    T = len(z['tick_ns']); n = np.diff(z['tr_ptr']); sec = np.flatnonzero(n > 0)
    if len(sec) < 100: continue
    gaps = np.diff(np.r_[-1, sec, T])          # includes leading and trailing silence (tail measured to the end of the day)
    thr = max(120, 10 * np.percentile(np.diff(sec), 99.9))
    t0 = pd.Timestamp(int(z['tick_ns'][0]))
    starts = np.r_[-1, sec][gaps > thr]
    for s, g in zip(starts, gaps[gaps > thr]):
        rows.append(dict(day=day, coin=coin, start=t0 + pd.Timedelta(seconds=int(s) + 1), end=t0 + pd.Timedelta(seconds=int(s + g)), seconds=int(g), threshold=float(thr)))
df = pd.DataFrame(rows); df.to_csv(REPO / 'data/processed/trade_gaps.csv', index=False)
print(df.to_string()); print(len(df), 'gaps;', int(df.seconds.sum()), 's total')
