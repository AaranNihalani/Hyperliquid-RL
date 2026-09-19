"""
Reconciles the two inventory-skew statistics used in Report 03 on one common set of rows (episodes_v2, candidate pool,
two-sided ticks, trading days 2025-12-08..11).

  within : Section 4.1 definition. Inventory ranks are taken WITHIN each episode (one address, one coin), the offset is
           averaged over rank deciles 0-1 and 8-9 across episodes, flat episodes skipped.
  pooled : evaluation definition. Inventory (in lots) is ranked across ALL rows pooled over addresses and coins; the mean
           offset of the lowest decile minus the highest decile; flat episodes skipped.
each with and without the training cap |inventory| <= 10 lots (1 lot = 0.01 BTC / 0.1 ETH / 2 SOL).
Run from repo root. Writes data/processed/skew_definition_reconciliation.csv.
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(REPO))
DAYS = ['2025-12-08', '2025-12-09', '2025-12-10', '2025-12-11']
LOT = {'BTC': 0.01, 'ETH': 0.1, 'SOL': 2.0}
CAP = 10.0


def within(rows):
    lo = hi = nlo = nhi = 0.0
    for _, g in rows.groupby(['address', 'coin', 'episode_id']):
        inv, off = g.inv.to_numpy(), g.off.to_numpy()
        if len(inv) < 10 or np.ptp(inv) == 0: continue
        b = np.clip(((rankdata(inv) - 1) / (len(inv) - 1) * 10).astype(int), 0, 9)
        lo += off[b <= 1].sum(); nlo += (b <= 1).sum(); hi += off[b >= 8].sum(); nhi += (b >= 8).sum()
    return lo / nlo - hi / nhi if nlo and nhi else np.nan


def pooled(rows):
    mx = rows.groupby(['address', 'coin', 'episode_id']).inv.transform(lambda x: np.abs(x).max())
    r = rows[mx >= 0.5 * rows.lot]
    rk = (rankdata(r.inv_lots) - 0.5) / len(r)
    return r.off[rk <= 0.1].mean() - r.off[rk > 0.9].mean()


def main():
    cand = pd.read_csv(REPO / 'data/processed/market_maker_candidates.csv')
    cset = set(zip(cand.address, cand.coin)); out = []
    for d in DAYS:
        parts = []
        for f in sorted(glob.glob(str(REPO / f'data/processed/episodes_v2/{d}_*_h*_1s.parquet'))):
            coin = f.split('_')[-3]
            e = pd.read_parquet(f, columns=['address', 'episode_id', 'inventory', 'reservation_offset_bps'])
            e = e[[(a, coin) in cset for a in e.address]].dropna(subset=['reservation_offset_bps'])
            e = e.rename(columns={'inventory': 'inv', 'reservation_offset_bps': 'off'}); e['coin'] = coin
            e['episode_id'] = e.episode_id.astype(str) + f.split('_')[-2]; parts.append(e)
        r = pd.concat(parts, ignore_index=True); r['lot'] = r.coin.map(LOT); r['inv_lots'] = r.inv / r.lot
        capped = r[r.inv_lots.abs() <= CAP]
        row = dict(day=d, rows=len(r), rows_capped=len(capped), within=within(r), within_cap=within(capped),
                   pooled=pooled(r), pooled_cap=pooled(capped))
        print(row, flush=True); out.append(row)
    pd.DataFrame(out).to_csv(REPO / 'data/processed/skew_definition_reconciliation.csv', index=False)


if __name__ == '__main__':
    main()
