"""
Characterizes real spread microstructure directly, per the professor's steer that if queue
dynamics pin the market spread near the minimum tick size most of the time, that mechanically
limits how much genuine variation there is for `half_spread` to encode -- independent of any
modelling choice on the RL side. Produces real figures/tables rather than a single scalar.

Two distributions, computed separately and compared:
  1. The MARKET's own best bid/ask spread (ask_px_0 - bid_px_0), from
     data/processed/lob_snapshots_highfreq/*.parquet -- this is what any participant, market
     maker or not, actually sees.
  2. Real market-maker candidates' own QUOTED half_spread (from episode files,
     data/processed/episodes/*.parquet) -- what they chose to quote at, conditional on choosing
     to quote at all.

Reports, per coin: the fraction of ticks at the minimum observed spread/half-spread ("pinned"),
and the full percentile distribution, so "always one tick" can be checked directly rather than
assumed.
"""
import sys
import glob
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(REPO))

from src.agents.rl_dataset import MANIFEST

COINS = ['BTC', 'ETH', 'SOL']
LOB_DIR = REPO / 'data' / 'processed' / 'lob_snapshots_highfreq'
FIG_DIR = REPO / 'figures' / 'order_flow'
OUT_CSV = REPO / 'data' / 'processed' / 'spread_microstructure.csv'


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def market_spread_stats(coin: str, max_days: int = 10):
    """Market best-bid/ask spread, pooled across up to max_days days for this coin."""
    files = sorted(glob.glob(str(LOB_DIR / f'*_{coin}_*.parquet')))[:max_days]
    spreads, n_raw, n_crossed = [], 0, 0
    for f in files:
        df = pd.read_parquet(f, columns=['bid_px_0', 'ask_px_0'])
        s = (df['ask_px_0'] - df['bid_px_0']).dropna()
        n_raw += len(s)
        # A handful of ticks show ask <= bid (spread <= 0): an async-staleness artifact between
        # the two sides' last update, the same class of issue documented in rl_dataset.py for
        # candidates' own quotes -- not a genuine crossed market. Dropped, not clipped, since
        # they are not valid observations of the real spread at all.
        valid = s[s > 0]
        n_crossed += len(s) - len(valid)
        spreads.append(valid.to_numpy())
    spreads = np.concatenate(spreads)
    min_spread = spreads.min()
    return dict(
        coin=coin, n_days=len(files), n_ticks=len(spreads), n_crossed_dropped=n_crossed,
        frac_crossed=n_crossed / n_raw,
        min_spread=min_spread, mean_spread=spreads.mean(),
        p10=np.percentile(spreads, 10), p50=np.percentile(spreads, 50),
        p90=np.percentile(spreads, 90),
        frac_at_min=(spreads == min_spread).mean(),
    ), spreads


def candidate_half_spread_stats(coin: str, fold_id: int = 5, max_files: int = 30):
    """Real candidates' own quoted half_spread, pooled across up to max_files episode files."""
    manifest = pd.read_parquet(MANIFEST)
    rows = manifest[(manifest['fold_id'] == fold_id) & (manifest['split'] == 'train') &
                     (manifest['coin'] == coin)].head(max_files)
    hs = []
    for _, row in rows.iterrows():
        df = pd.read_parquet(row['file_path'], columns=['half_spread'])
        hs.append(df['half_spread'].dropna().to_numpy())
    hs = np.concatenate(hs)
    min_hs = hs.min()
    return dict(
        coin=coin, n_files=len(rows), n_ticks=len(hs),
        min_half_spread=min_hs, mean_half_spread=hs.mean(),
        p10=np.percentile(hs, 10), p50=np.percentile(hs, 50), p90=np.percentile(hs, 90),
        frac_at_min=(hs == min_hs).mean(),
    ), hs


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    market_rows, cand_rows = [], []
    market_arrays, cand_arrays = {}, {}

    for coin in COINS:
        log(f"{coin}: computing market spread stats")
        stats, arr = market_spread_stats(coin)
        log(f"  {stats}")
        market_rows.append(stats)
        market_arrays[coin] = arr

        log(f"{coin}: computing candidate half_spread stats")
        stats, arr = candidate_half_spread_stats(coin)
        log(f"  {stats}")
        cand_rows.append(stats)
        cand_arrays[coin] = arr

    market_df = pd.DataFrame(market_rows)
    cand_df = pd.DataFrame(cand_rows)
    market_df.to_csv(str(OUT_CSV).replace('.csv', '_market.csv'), index=False)
    cand_df.to_csv(str(OUT_CSV).replace('.csv', '_candidates.csv'), index=False)
    log(f"wrote {OUT_CSV.parent}/spread_microstructure_{{market,candidates}}.csv")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # Market top-of-book spread and candidates' own quoted spread live on very different absolute
    # scales (candidates often quote well away from the best price, not just at the top of book),
    # so a single shared x-range for both series would leave one invisible (as it did for ETH/SOL
    # in an earlier version of this figure) -- each series gets its own row and its own range.
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey=False)
    for col, coin in enumerate(COINS):
        m = market_arrays[coin]
        c = cand_arrays[coin]
        axes[0, col].hist(m, bins=60, range=(m.min(), np.percentile(m, 99)),
                           color='tab:blue', density=True)
        axes[0, col].set_title(coin)
        axes[1, col].hist(2 * c, bins=60, range=(np.percentile(2 * c, 0.1), np.percentile(2 * c, 99)),
                           color='tab:orange', density=True)
        axes[1, col].set_xlabel('spread (price units)')
    axes[0, 0].set_ylabel('market best bid/ask\nspread, density')
    axes[1, 0].set_ylabel('candidate own quoted\nspread (2x half_spread), density')
    fig.suptitle('Market spread vs. real market-maker candidates\' quoted spread (independent x-ranges per row)')
    fig.tight_layout()
    fig.savefig(FIG_DIR / '01_spread_microstructure.png', dpi=150, bbox_inches='tight')
    log(f"saved {FIG_DIR / '01_spread_microstructure.png'}")
    log("done.")


if __name__ == '__main__':
    main()
