"""Address selection by quoting tightness (episodes_v2).
bid_dist = half_spread_bps - reservation_offset_bps, ask_dist = half_spread_bps + reservation_offset_bps (distances of the own best
bid / ask from the mid, bps).  tight = two-sided & bid_dist <= thr & ask_dist <= thr.  share(address, coin) = tight rows / ALL rows of
that (address, coin) over the given days (rows of hours where the address is present).  select_tight returns those with share >= min_share."""
import json, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[3]
EP = REPO / 'data/processed/episodes_v2'
SEL_DIR = REPO / 'experiments/logged_offline/selection'
COINS = ['BTC', 'ETH', 'SOL']


def tight_mask(half, resv, two, thr=2.0):
    return two & ((half - resv) <= thr) & ((half + resv) <= thr)


def _count(args):
    date, coin, thr = args; tot = {}; tight = {}
    for h in range(24):
        p = EP / f'{date}_{coin}_h{h:02d}_1s.parquet'
        if not p.exists(): continue
        d = pd.read_parquet(p, columns=['address', 'quote_state', 'half_spread_bps', 'reservation_offset_bps'])
        two = (d.quote_state.to_numpy() == 3) & d.half_spread_bps.notna().to_numpy()
        t = tight_mask(d.half_spread_bps.to_numpy(), d.reservation_offset_bps.to_numpy(), two, thr)
        g = pd.DataFrame({'a': d.address.to_numpy(), 't': t}).groupby('a').t.agg(['size', 'sum'])
        for a, (n, s) in g.iterrows(): tot[a] = tot.get(a, 0) + int(n); tight[a] = tight.get(a, 0) + int(s)
    return coin, tot, tight


def tight_shares(days, thr=2.0, workers=6):
    """DataFrame (address, coin, rows, tight_rows, share) over `days`."""
    agg = {}
    with ProcessPoolExecutor(workers) as ex:
        for coin, tot, tight in ex.map(_count, [(d, c, thr) for d in days for c in COINS]):
            for a in tot:
                r = agg.setdefault((a, coin), [0, 0]); r[0] += tot[a]; r[1] += tight[a]
    df = pd.DataFrame([(a, c, n, s) for (a, c), (n, s) in agg.items()], columns=['address', 'coin', 'rows', 'tight_rows'])
    df['share'] = df.tight_rows / df.rows
    return df


def select_tight(days, min_share, thr=2.0, shares=None):
    df = shares if shares is not None else tight_shares(days, thr)
    return df[df.share >= min_share].sort_values('share', ascending=False).reset_index(drop=True)


if __name__ == '__main__':
    days = ['2025-12-08', '2025-12-09', '2025-12-10']; SEL_DIR.mkdir(parents=True, exist_ok=True)
    sh = tight_shares(days)
    lab = pd.read_csv(REPO / 'data/processed/market_maker_candidate_labels.csv'); cand = set(zip(lab.address, lab.coin))
    sh = sh[[k in cand for k in zip(sh.address, sh.coin)]]
    sh.to_csv(SEL_DIR / 'shares_train.csv', index=False)
    for name, m in (('tight25', .25), ('tight10', .10)):
        s = select_tight(days, m, shares=sh); s.to_csv(SEL_DIR / f'{name}.csv', index=False)
        print(name, len(s), s.groupby('coin').size().to_dict(), 'rows', int(s.rows.sum()))
    # persistence on the validation day
    v = tight_shares(['2025-12-11']).set_index(['address', 'coin'])
    for name in ('tight25', 'tight10'):
        s = pd.read_csv(SEL_DIR / f'{name}.csv'); m = [(a, c) in v.index for a, c in zip(s.address, s.coin)]
        vv = v.loc[[(a, c) for a, c, k in zip(s.address, s.coin, m) if k]]
        thr = .25 if name == 'tight25' else .10
        print(name, 'present on 12-11:', int(sum(m)), '/', len(s), 'pooled tight share on 12-11:', round(vv.tight_rows.sum() / vv.rows.sum(), 3),
              'train pooled:', round(s.tight_rows.sum() / s.rows.sum(), 3), 'still >= thr:', int((vv.share >= thr).sum()),
              'median share 12-11:', round(float(vv.share.median()), 3))
