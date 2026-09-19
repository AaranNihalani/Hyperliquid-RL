"""
Does the Report 00 candidate set miss fast at-touch quoters?  Screens the full scored universe (market_maker_scored.parquet)
for address-coin rows that look like fast passive quoters (post-only share >= 0.9, maker ratio >= 0.9, >= 1e6 orders, median
order lifetime < 1 s) and reports how many are outside the 169 candidates, their rank, and which score components put them
below the cutoff.  Feature-level screen only: whether they quote at the touch needs their quotes rebuilt (not done here).
Run from repo root.  Writes data/processed/fast_maker_screen.csv.
"""
from pathlib import Path
import pandas as pd

REPO = Path(__file__).resolve().parent.parent.parent.parent
P = REPO / 'data/processed'


def main():
    s = pd.read_parquet(P / 'market_maker_scored.parquet')
    c = pd.read_csv(P / 'market_maker_candidates.csv')
    ck = set(zip(c.address, c.coin))
    s['candidate'] = [(a, b) in ck for a, b in zip(s.address, s.coin)]
    s['rank'] = s.mm_score.rank(ascending=False)
    fast = s[(s.alo_frac >= 0.9) & (s.maker_ratio >= 0.9) & (s.order_count >= 1e6) & (s.median_lifetime_ms < 1000)]
    out = fast[~fast.candidate].sort_values('rank')
    out[['address', 'coin', 'mm_score', 'rank', 'order_count', 'trade_count', 'median_lifetime_ms', 'quote_uptime',
         'two_sided_coverage', 'maker_ratio', 'active_days']].to_csv(P / 'fast_maker_screen.csv', index=False)
    print(f'fast passive quoters in the scored universe: {len(fast)}; candidates {int(fast.candidate.sum())}; outside {len(out)}')
    print('outside: rank quartiles', out['rank'].quantile([0, .25, .5, .75, 1]).round(0).tolist(),
          '| median two-sided coverage outside %.3f vs inside %.3f' % (out.two_sided_coverage.median(),
                                                                       fast[fast.candidate].two_sided_coverage.median()))
    print('outside by coin:', out.coin.value_counts().to_dict(), '| within 50 ranks of the cutoff:', int((out['rank'] <= 220).sum()))
    print('candidates with median lifetime < 1 s:', int((c.median_lifetime_ms < 1000).sum()), 'of', len(c))


if __name__ == '__main__':
    main()
