"""
Report 02 addition: does the Avellaneda-Stoikov model's spread behave like Report 00's real
identified market makers' spread does, at the same moments in time? The AS benchmark (Section 8)
already shows the model losing money on SOL because it prices no adverse-selection risk; this
checks the mechanism directly by comparing the model's quoted spread against real candidates'
actual quoted spread on the same day. Expectation: real market makers widen their spreads heavily
in volatile periods too, filling only on large trades exactly when adverse selection is worst --
if AS's spread tracks real MMs' spread shape but the model still loses money, that's further
evidence the gap is specifically the missing adverse-selection term, not a miscalibrated model.

Uses SOL, 2025-12-09 (the AS benchmark's worst day, already diagnosed in as_sol_diagnosis.py:
577 buy / 575 sell fills, mean adverse move $0.054 in the 60s after each fill). Real MM spread is
the per-tick median quoted spread (own_ask - own_bid) across every Report 00 SOL candidate with a
live two-sided quote at that tick, reconstructed from book_diffs 'new' events exactly as in
episode_construction_full.py. AS's spread is its own closed-form formula, using the same
train-fitted k/A/eta and this day's own sigma already used in as_benchmark_full.py/
as_sol_diagnosis.py.

Run from repo root.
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

DATE, COIN = '2025-12-09', 'SOL'
# eta corrected to the per-coin, day-average calibration in as_eta_calibration.py (matches
# as_benchmark_full.py); earlier, superseded values used a price-ratio scaling rule, then a
# start-of-day-only calibration point, both since dropped.
A, K, ETA = 13391826.552866379, 55.330966799868904, 5.385778e-03


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


next_date = (pd.Timestamp(DATE) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
day_start = pd.Timestamp(DATE) + pd.Timedelta(hours=6)
day_end = day_start + pd.Timedelta(days=1)

candidates = pd.read_csv(PROC / 'market_maker_candidates.csv')
addrs = set(candidates.loc[candidates['coin'] == COIN, 'address'])
log(f"{len(addrs)} SOL candidates")

# trades, for AS's own reference price / mid and sigma (matches as_sol_diagnosis.py exactly)
tr_frames = [read_trades(str(TRADES), date=DATE, coins=[COIN])]
try:
    tr_frames.append(read_trades(str(TRADES), date=next_date, coins=[COIN]))
except ValueError:
    pass
trades = pd.concat(tr_frames, ignore_index=True)
trades = trades[(trades['time'] >= day_start) & (trades['time'] < day_end)]
trades = trades.sort_values('time', kind='mergesort').reset_index(drop=True)
log(f"{len(trades):,} trades loaded")

day_agg = pd.read_parquet(PROC / 'of_trading_days.parquet')
day_sigma_rel = day_agg[(day_agg['trading_day'] == pd.Timestamp(DATE)) &
                         (day_agg['coin'] == COIN)]['realized_vol'].iloc[0]
ref_price = trades['px'].median()
day_sigma = day_sigma_rel * ref_price
log(f"ref_price=${ref_price:.2f}, day_sigma=${day_sigma:.4f}")

ticks = pd.date_range(day_start, day_end, freq=f'{TICK_S}s', inclusive='left')

# order_statuses, to resolve quote (book_diffs 'new') timestamps -- same pattern as
# episode_construction_full.py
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
log(f"{len(quotes):,} candidate quote (new) events loaded")

relevant_oids = set(quotes['oid'].unique())
ts_orders = orders[orders['oid'].isin(relevant_oids)]
open_ts = ts_orders.sort_values('ts', kind='mergesort').groupby('oid')['ts'].first()
quotes['ts'] = pd.to_datetime(quotes['oid'].map(open_ts).astype('int64'))
quotes = quotes.dropna(subset=['ts'])

# per-candidate quoted spread, reconstructed exactly as in episode_construction_full.py
spread_by_addr = {}
for addr in addrs & set(quotes['user'].unique()):
    addr_quotes = quotes[quotes['user'] == addr]
    bids = addr_quotes[addr_quotes['side'] == 'B'].groupby('ts')['px'].last()
    asks = addr_quotes[addr_quotes['side'] == 'A'].groupby('ts')['px'].last()
    own_bid = bids.reindex(ticks, method='ffill')
    own_ask = asks.reindex(ticks, method='ffill')
    spread_by_addr[addr] = own_ask - own_bid
log(f"{len(spread_by_addr)} candidates had at least one live quote this day")

spread_df = pd.DataFrame(spread_by_addr, index=ticks)
real_mm_spread = spread_df.median(axis=1)
real_mm_n = spread_df.notna().sum(axis=1)

# AS's own spread formula (same as as_benchmark_pilot.py's run_as_backtest), evaluated at
# each tick using this day's fixed, train-fitted k/A/eta and own-day sigma
time_left_frac = np.maximum((day_end - ticks).total_seconds(), 0) / 86400.0
as_spread = ETA * (day_sigma ** 2) * time_left_frac + (2 / ETA) * np.log(1 + ETA / K)
as_spread = pd.Series(as_spread, index=ticks)

valid = real_mm_spread.notna() & (real_mm_n >= 5)
corr = real_mm_spread[valid].corr(as_spread[valid])
log(f"correlation (real MM median spread vs AS spread, ticks with >=5 live candidates): {corr:.3f}")
log(f"real MM median spread: mean=${real_mm_spread[valid].mean():.4f}, "
    f"AS spread: mean=${as_spread[valid].mean():.4f}")

# ---------------------------------------------------------------------------
# plot
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, height_ratios=[2, 1])
ax = axes[0]
ax.plot(ticks[valid], real_mm_spread[valid], color='#5DA5DA', linewidth=1.2,
        label='real candidates, median quoted spread')
ax2 = ax.twinx()
ax2.plot(ticks[valid], as_spread[valid], color='#F0A868', linewidth=1.4,
         label='AS model spread')
ax2.grid(False)
ax.set_ylabel('real MM spread (USD)', color='#5DA5DA')
ax2.set_ylabel('AS spread (USD)', color='#F0A868')
ax.set_title(f'SOL {DATE}: real market-maker spread vs.\\ AS model spread')
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left', frameon=False)

axes[1].plot(ticks[valid], real_mm_n[valid], color='gray', linewidth=1.0)
axes[1].set_ylabel('# candidates quoting')
axes[1].set_xlabel('time (UTC)')

fig.tight_layout()
out = FIG_DIR / '14_as_vs_real_mm_spread.png'
fig.savefig(out)
log(f"saved {out}")
