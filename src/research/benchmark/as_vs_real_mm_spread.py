"""
Report 02 addition: does the Avellaneda-Stoikov model's spread behave like Report 00's real
identified market makers' spread does, at the same moments in time? The AS benchmark (Section 8)
shows the model losing money on ETH and SOL because it prices no adverse-selection risk; this
checks the mechanism directly by comparing the model's quoted spread against real candidates'
actual quoted spread on the same day, for all three coins. Expectation: real market makers widen
their spreads heavily in volatile periods too, filling only on large trades exactly when adverse
selection is worst -- if AS's spread tracks real MMs' spread shape but the model still loses
money, that's further evidence the gap is specifically the missing adverse-selection term, not a
miscalibrated model.

Each coin uses one of its own high-volatility test days from the AS benchmark, chosen as a
representative day rather than strictly the single worst (day-to-day ranking is sensitive to the
exact calibration and shouldn't be over-read with only 6 test days per coin): BTC 2025-12-17
(its only losing day), ETH 2025-12-10 (largest loss), SOL 2025-12-09 (previously diagnosed in
detail). Real MM spread is the per-tick median quoted spread (own_ask - own_bid) across every
Report 00 candidate for that coin with a live two-sided quote at that tick, reconstructed from
book_diffs 'new' events. AS's spread is its own closed-form formula, using each coin's
train-fitted k/A and day-average-calibrated eta and that day's own sigma.

Run from repo root -- reads a full day of book_diffs per coin, heaviest for BTC.
"""

import sys
import time
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent.parent
DATA = REPO / 'data'
TRADES = DATA / 'trades'
ORDERS = DATA / 'order_statuses'
BOOKDIFFS = DATA / 'book_diffs'
MAPDIR = DATA / 'mapdir'
PROC = DATA / 'processed'
FIG_DIR = REPO / 'figures' / 'order_flow'

sys.path.insert(0, str(REPO))

import yaml
import numpy as np
import pandas as pd
from src.data.read_data import read_trades, read_orders, read_book_diffs
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': '#EBEBEB', 'grid.linewidth': 0.5,
    'font.family': 'sans-serif', 'font.size': 10, 'axes.titlesize': 11,
    'axes.titleweight': 'bold', 'axes.labelsize': 10,
    'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
    'figure.dpi': 120, 'savefig.dpi': 150, 'savefig.bbox': 'tight',
})

CONFIG = yaml.safe_load(open(REPO / 'configs' / 'base.yaml'))
TICK_S = CONFIG['env']['tick_freq_s']

# per-coin: representative day, train-fitted A/k (candidate-independent, unaffected by the 1%
# threshold change), day-average-calibrated eta (recalibrated against the 169-candidate set --
# must match as_benchmark_full.py's ETA dict)
COIN_PARAMS = {
    'BTC': dict(date='2025-12-17', A=42312.70912372557, K=0.1540479806920967, ETA=2.666280e-05),
    'ETH': dict(date='2025-12-10', A=1210138.8880018585, K=2.976649268511238, ETA=3.281289e-04),
    'SOL': dict(date='2025-12-09', A=13391826.552866379, K=55.330966799868904, ETA=9.761214e-03),
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


if __name__ == '__main__':
    candidates = pd.read_csv(PROC / 'market_maker_candidates.csv')
    day_agg = pd.read_parquet(PROC / 'of_trading_days.parquet')
    
    results = {}
    for COIN, p in COIN_PARAMS.items():
        DATE, A, K, ETA = p['date'], p['A'], p['K'], p['ETA']
        next_date = (pd.Timestamp(DATE) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        day_start = pd.Timestamp(DATE) + pd.Timedelta(hours=6)
        day_end = day_start + pd.Timedelta(days=1)
    
        addrs = set(candidates.loc[candidates['coin'] == COIN, 'address'])
        log(f"{COIN} {DATE}: {len(addrs)} candidates")
    
        tr_frames = [read_trades(str(TRADES), date=DATE, coins=[COIN])]
        try:
            tr_frames.append(read_trades(str(TRADES), date=next_date, coins=[COIN]))
        except ValueError:
            pass
        trades = pd.concat(tr_frames, ignore_index=True)
        trades = trades[(trades['time'] >= day_start) & (trades['time'] < day_end)]
        trades = trades.sort_values('time', kind='mergesort').reset_index(drop=True)
    
        day_sigma_rel = day_agg[(day_agg['trading_day'] == pd.Timestamp(DATE)) &
                                 (day_agg['coin'] == COIN)]['realized_vol'].iloc[0]
        ref_price = trades['px'].median()
        day_sigma = day_sigma_rel * ref_price
        log(f"  {len(trades):,} trades, ref_price=${ref_price:.2f}, day_sigma=${day_sigma:.4f}")
    
        ticks = pd.date_range(day_start, day_end, freq=f'{TICK_S}s', inclusive='left')
    
        order_frames = []
        for d in [DATE, next_date]:
            try:
                order_frames.append(read_orders(str(ORDERS), str(MAPDIR), date=d, coin=COIN.lower(),
                                                 columns=['ts', 'oid'], apply_labels=False))
            except ValueError:
                continue
        orders = pd.concat(order_frames, ignore_index=True)
    
        bd_frames = []
        for d, hours in [(DATE, range(6, 24)), (next_date, range(0, 6))]:
            for h in hours:
                try:
                    bd_h = read_book_diffs(str(BOOKDIFFS), date=d, hour=h, coins=[COIN])
                except ValueError:
                    continue
                bd_h = bd_h[bd_h['user'].isin(addrs) & (bd_h['diff_type'] == 'new')]
                if len(bd_h):
                    bd_frames.append(bd_h)
        quotes = pd.concat(bd_frames, ignore_index=True)
        log(f"  {len(quotes):,} candidate quote (new) events loaded")
    
        relevant_oids = set(quotes['oid'].unique())
        ts_orders = orders[orders['oid'].isin(relevant_oids)]
        open_ts = ts_orders.sort_values('ts', kind='mergesort').groupby('oid')['ts'].first()
        quotes['ts'] = pd.to_datetime(quotes['oid'].map(open_ts).astype('int64'))
        quotes = quotes.dropna(subset=['ts'])
    
        spread_by_addr = {}
        for addr in addrs & set(quotes['user'].unique()):
            addr_quotes = quotes[quotes['user'] == addr]
            bids = addr_quotes[addr_quotes['side'] == 'B'].groupby('ts')['px'].last()
            asks = addr_quotes[addr_quotes['side'] == 'A'].groupby('ts')['px'].last()
            own_bid = bids.reindex(ticks, method='ffill')
            own_ask = asks.reindex(ticks, method='ffill')
            spread_by_addr[addr] = own_ask - own_bid
        log(f"  {len(spread_by_addr)} candidates had at least one live quote this day")
    
        spread_df = pd.DataFrame(spread_by_addr, index=ticks)
        real_mm_spread = spread_df.median(axis=1)
        real_mm_n = spread_df.notna().sum(axis=1)
    
        time_left_frac = np.maximum((day_end - ticks).total_seconds(), 0) / 86400.0
        as_spread = ETA * (day_sigma ** 2) * time_left_frac + (2 / ETA) * np.log(1 + ETA / K)
        as_spread = pd.Series(as_spread, index=ticks)
    
        valid = real_mm_spread.notna() & (real_mm_n >= 5)
        corr = real_mm_spread[valid].corr(as_spread[valid])
        log(f"  correlation: {corr:.3f}, real MM spread mean=${real_mm_spread[valid].mean():.4f}, "
            f"AS spread mean=${as_spread[valid].mean():.4f}")
    
        results[COIN] = dict(date=DATE, ticks=ticks, valid=valid, real_mm_spread=real_mm_spread,
                              real_mm_n=real_mm_n, as_spread=as_spread, corr=corr)
    
    # ---------------------------------------------------------------------------
    # combined 3-row plot, one row per coin
    # ---------------------------------------------------------------------------
    fig, axes = plt.subplots(3, 1, figsize=(9, 11), height_ratios=[1, 1, 1])
    for ax, coin in zip(axes, ['BTC', 'ETH', 'SOL']):
        r = results[coin]
        ticks, valid = r['ticks'], r['valid']
        ax.plot(ticks[valid], r['real_mm_spread'][valid], color='#5DA5DA', linewidth=1.1,
                label='real candidates, median quoted spread')
        ax2 = ax.twinx()
        ax2.plot(ticks[valid], r['as_spread'][valid], color='#F0A868', linewidth=1.3,
                 label='AS model spread')
        ax2.grid(False)
        ax.set_ylabel('real MM spread (USD)', color='#5DA5DA')
        ax2.set_ylabel('AS spread (USD)', color='#F0A868')
        # correlation deliberately not shown: both series are non-stationary (AS's spread is a
        # deterministic decay, not a fluctuation around a stable level), so a Pearson correlation
        # between them is not a meaningful statistic -- see Report 02 Section 8 for why
        ax.set_title(f'{coin} {r["date"]}: real market-maker spread vs. AS model spread')
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left', frameon=False, fontsize=8)
    axes[-1].set_xlabel('time (UTC)')
    
    fig.tight_layout()
    out = FIG_DIR / '14_as_vs_real_mm_spread.png'
    fig.savefig(out)
    log(f"saved {out}")
