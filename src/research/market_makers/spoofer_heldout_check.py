"""
Held-out test of the 'curated subset' inventory-skew sign flip (spoofer_profitability_check.py).

The original check ranks candidates by profit on the SAME fold-5 train ticks on which the skew is
then measured, so the top-profit group is selected on outcome. Here, for each day d in the fold's
train days, the top-profit x long-lifetime group is chosen from profit on the OTHER two days and
the inventory skew is measured only on day d (leave-one-day-out). A permutation null draws random
candidate groups of the same size on the held-out day.

Skew statistic D = mean reservation_offset (bps) in inventory-rank deciles 0-1 minus deciles 8-9
(positive D = quotes lean up when short and down when long, the desired inventory response).
Run from repo root.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(REPO))

from src.agents.rl_dataset import MANIFEST
from src.research.market_makers.spoofer_profitability_check import (
    N_BINS, new_accumulator, accumulate, CANDIDATES_PATH)

N_PERM = 2000
SEED = 0


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def skew(acc):
    n = acc['resv_n']
    m = np.where(n > 0, acc['resv_sum'] / np.maximum(n, 1), np.nan)
    lo = (acc['resv_sum'][:2].sum() / max(acc['resv_n'][:2].sum(), 1))
    hi = (acc['resv_sum'][8:].sum() / max(acc['resv_n'][8:].sum(), 1))
    return lo - hi, lo, hi


def main():
    fold = 5
    manifest = pd.read_parquet(MANIFEST)
    rows = manifest[(manifest['fold_id'] == fold) & (manifest['split'] == 'train')]
    days = sorted(rows['date'].unique())
    log(f"train days {days}, {len(rows)} files")
    profit = {}   # (key, date) -> profit
    acc = {}      # (key, date) -> accumulator
    t0 = time.time()
    for i, (_, r) in enumerate(rows.iterrows()):
        df = pd.read_parquet(r['file_path'], columns=['address', 'episode_id', 'inventory',
                             'reservation_offset', 'quote_state', 'trading_pnl', 'holding_pnl'])
        for (addr, eid), g in df.groupby(['address', 'episode_id']):
            k = ((addr, r['coin']), r['date'])
            profit[k] = profit.get(k, 0.0) + g['trading_pnl'].sum() + g['holding_pnl'].sum()
            a = acc.setdefault(k, new_accumulator())
            accumulate(a, g['inventory'].to_numpy(), g['quote_state'].to_numpy(),
                       g['reservation_offset'].to_numpy())
        if (i + 1) % 40 == 0:
            log(f"  {i+1}/{len(rows)} files, {time.time()-t0:.0f}s")

    cands = pd.read_csv(CANDIDATES_PATH)
    cands['key'] = list(zip(cands['address'], cands['coin']))
    cands['life_terc'] = pd.qcut(cands['median_lifetime_ms'], 3, labels=['short', 'mid', 'long'])
    life = dict(zip(cands['key'], cands['life_terc']))
    keys_all = sorted({k for (k, d) in acc})

    def merged(keys, dset):
        out = new_accumulator()
        for k in keys:
            for d in dset:
                if (k, d) in acc:
                    for f in out:
                        out[f] += acc[(k, d)][f]
        return out

    rng = np.random.default_rng(SEED)
    results = []
    for held in days:
        others = [d for d in days if d != held]
        prof = {k: sum(profit.get((k, d), 0.0) for d in others) for k in keys_all
                if any((k, d) in acc for d in others) and (k, held) in acc}
        ks = list(prof)
        pv = pd.Series(prof)
        terc = pd.qcut(pv, 3, labels=['bottom', 'mid', 'top'])
        grp = [k for k in ks if terc[k] == 'top' and life.get(k) == 'long']
        base = skew(merged(ks, [held]))
        cur = skew(merged(grp, [held]))
        null = []
        for _ in range(N_PERM):
            samp = [ks[j] for j in rng.choice(len(ks), size=len(grp), replace=False)]
            null.append(skew(merged(samp, [held]))[0])
        null = np.array(null)
        p = float((null >= cur[0]).mean())
        log(f"held-out {held}: n_group={len(grp)}/{len(ks)}  D_group={cur[0]:+.2f} "
            f"(short {cur[1]:+.2f} / long {cur[2]:+.2f})  D_all={base[0]:+.2f}  "
            f"null mean={null.mean():+.2f} sd={null.std():.2f}  one-sided p={p:.3f}")
        results.append(dict(held_out_day=held, n_group=len(grp), n_all=len(ks), D_group=cur[0],
                            resv_short=cur[1], resv_long=cur[2], D_all=base[0],
                            null_mean=null.mean(), null_sd=null.std(), p_one_sided=p))
    out = REPO / 'data' / 'processed' / 'spoofer_heldout_check.csv'
    pd.DataFrame(results).to_csv(out, index=False)
    log(f"saved {out}")


if __name__ == '__main__':
    main()
