"""
Inventory-skew check on the CORRECTED episode corpus (episodes_v2), with a leave-one-day-out selection test.

Repeats spoofer_profitability_check.py / spoofer_heldout_check.py on episodes_v2 (causal features, own quotes
rebuilt from timestamped order events with cancels and IOC remainders handled, inventory in coin units).
The earlier checks ran on the original corpus, whose quote labels were stale (order-creation events only).

Skew statistic D = mean reservation_offset_bps in within-episode inventory-rank deciles 0-1 minus deciles 8-9
(average ranks, constant-inventory episodes skipped, two-sided ticks only). D > 0 means quotes lean up when short
and down when long, the desired inventory response.

Groups: all candidates; top-profit x long-lifetime, where profit is RAW (trading_pnl_raw + holding_pnl_raw -
fee_raw) summed over the other two train days (leave-one-day-out); a random-group permutation null of the
same size. Run from repo root.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(REPO))

MANIFEST = REPO / 'data/processed/rolling_fold_manifest_v2.parquet'
CANDS = REPO / 'data/processed/market_maker_candidates.csv'
N_PERM = 2000


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def episode_stats(inv, off):
    """(sum_lo, n_lo, sum_hi, n_hi): offset sums in inventory-rank deciles 0-1 and 8-9."""
    n = len(inv)
    if n < 10 or np.ptp(inv) == 0:
        return None
    r = (rankdata(inv, method='average') - 1) / max(n - 1, 1) * 100.0
    b = np.clip((r / 10.0).astype(int), 0, 9)
    lo, hi = (b <= 1), (b >= 8)
    return off[lo].sum(), lo.sum(), off[hi].sum(), hi.sum()


def main():
    fold = 5
    m = pd.read_parquet(MANIFEST)
    rows = m[(m.fold_id == fold) & (m.split == 'train')]
    days = sorted(rows.date.unique())
    log(f"fold {fold} train days {days}, {len(rows)} files")
    acc, profit = {}, {}
    t0 = time.time()
    cols = ['address', 'episode_id', 'inventory', 'reservation_offset_bps', 'trading_pnl_raw',
            'holding_pnl_raw', 'fee_raw']
    for i, (_, r) in enumerate(rows.iterrows()):
        df = pd.read_parquet(r.file_path, columns=cols)
        for (addr, eid), g in df.groupby(['address', 'episode_id']):
            k = ((addr, r.coin), r.date)
            profit[k] = profit.get(k, 0.0) + float((g.trading_pnl_raw + g.holding_pnl_raw - g.fee_raw).sum())
            off = g.reservation_offset_bps.to_numpy()
            ok = ~np.isnan(off)
            st = episode_stats(g.inventory.to_numpy()[ok], off[ok])
            if st is not None:
                a = acc.setdefault(k, np.zeros(4))
                a += st
        if (i + 1) % 60 == 0:
            log(f"  {i+1}/{len(rows)} files, {time.time()-t0:.0f}s")

    cands = pd.read_csv(CANDS)
    cands['key'] = list(zip(cands.address, cands.coin))
    cands['life'] = pd.qcut(cands.median_lifetime_ms, 3, labels=['short', 'mid', 'long'])
    life = dict(zip(cands.key, cands.life))
    keys_all = sorted({k for (k, d) in acc})

    def D(keys, dset):
        a = np.zeros(4)
        for k in keys:
            for d in dset:
                if (k, d) in acc:
                    a += acc[(k, d)]
        if a[1] == 0 or a[3] == 0:
            return np.nan, np.nan, np.nan
        lo, hi = a[0] / a[1], a[2] / a[3]
        return lo - hi, lo, hi

    log("== pooled all candidates, all 3 train days ==")
    d_all = D(keys_all, days)
    log(f"D_all={d_all[0]:+.2f} (short {d_all[1]:+.2f} / long {d_all[2]:+.2f}) over {len(keys_all)} candidates")
    rng = np.random.default_rng(0)
    out = []
    for held in days:
        others = [d for d in days if d != held]
        ks = [k for k in keys_all if (k, held) in acc and any((k, d) in acc for d in others)]
        pv = pd.Series({k: sum(profit.get((k, d), 0.0) for d in others) for k in ks})
        terc = pd.qcut(pv, 3, labels=['bottom', 'mid', 'top'])
        grp = [k for k in ks if terc[k] == 'top' and life.get(k) == 'long']
        cur, base = D(grp, [held]), D(ks, [held])
        null = np.array([D([ks[j] for j in rng.choice(len(ks), size=len(grp), replace=False)], [held])[0]
                         for _ in range(N_PERM)])
        p = float((null >= cur[0]).mean())
        log(f"held-out {held}: group n={len(grp)}/{len(ks)} D_group={cur[0]:+.2f} (short {cur[1]:+.2f} / long "
            f"{cur[2]:+.2f})  D_all={base[0]:+.2f}  null {np.nanmean(null):+.2f}+-{np.nanstd(null):.2f}  p={p:.3f}")
        out.append(dict(held_out_day=held, n_group=len(grp), n_all=len(ks), D_group=cur[0], D_all=base[0],
                        null_mean=np.nanmean(null), null_sd=np.nanstd(null), p_one_sided=p))
    pd.DataFrame(out).to_csv(REPO / 'data/processed/inventory_skew_check_v2.csv', index=False)
    log("saved data/processed/inventory_skew_check_v2.csv")


if __name__ == '__main__':
    main()
